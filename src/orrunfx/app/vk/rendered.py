# SPDX-License-Identifier: GPL-3.0-or-later
"""Rendered: Orrun Render's real-time path tracing in the Vulkan viewport (``orrunrender.slang.SlangViewport``:
FR4 light caches on brick facings, a cached 1-spp frame and the denoiser while the view moves, converging when it
is still; FR5 brick levels of detail by footprint and a frame-time budget).

The scene handed to the renderer is built from what the viewport shows: the displayed field node's brick store
(its full bake, read as the renderer's ``BrickSet`` without a copy of the distances) in the display colour, the
scene's Look (lamps and world) and the viewport's camera.
A field made only of textured imports (Field Import, moved or joined: ``import_nodes.textured_parts``) is drawn
from the imported stores themselves, with their surface tiles (colour, roughness + metal, occlusion, normals).
The renderer is made again when the store changes (a new bake), and only re-cameraed when the view moves.

Textures (preference ``render.textures``): "auto" keeps texel tiles until a scene's tiles pass the texture budget,
then the largest stores with a baked neural model go neural; stores the renderer wants neural but finds no model
for are baked in the background (:class:`NtcBaker`, on its own device) and the view is made again when one is
ready (one baker for the app, each bake in its own process). "full" never goes neural; "neural" bakes every
textured store first.

``register()`` makes the Rendered button appear (``view_modes.register_renderer``); ``make_viewport`` calls it when
the Vulkan viewport is the app's view.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from ...render.orrun import brickset_from_store, tile_channels, volume_grids  # noqa: F401 - Rendered's and the bakes' reader

FILM_SETTLE_S = 0.3  # a changed shot (frame, visibility, Look) waits this long before the film preview's rebuild
STILL_FRAMES = 256  # frames a still view keeps converging before the viewport stops asking for more
GAS_SETTLE_S = 0.4  # new gas frames this close together (playback) keep the traced scene; it takes the gas once still


def scene_camera(camera, width: int, height: int):
    """The renderer's camera for the viewport's orbit camera (its fov is vertical; the renderer's horizontal)."""
    from orrunrender.scene import Camera

    eye = np.asarray(camera.eye(), float)
    hfov = 2.0 * math.atan(math.tan(0.5 * camera.fov) * width / max(1, height))
    return Camera(position=tuple(eye), target=tuple(float(v) for v in camera.target), up=(0.0, 0.0, 1.0),
                  fov_deg=math.degrees(hfov), width=int(width), height=int(height))


def gas_looks() -> dict:
    """orrunrender.volume.GAS_LOOKS (the viewport's gas pass reads Orrun Render through this promoted module)."""
    from orrunrender.volume import GAS_LOOKS

    return GAS_LOOKS


def blackbody_table() -> np.ndarray:
    """Orrun Render's blackbody table (rgb of luminance 1, norm per 20 K), built once."""
    from orrunrender import volume as RV

    if RV._BB is None:
        RV._BB = RV._bb_table()
    return RV._BB


gas_grids = volume_grids  # the snapshot's gas volume as orrunrender.volume grids (render/orrun.py)


def render_colour(viewport, look) -> tuple[str, str]:
    """The (view, display) Rendered shows: the scene's Render Settings colour, so the preview looks as the final
    will; the Look's view when the window has no scene."""
    win = viewport.window() if callable(getattr(viewport, "window", None)) else None
    rs = getattr(getattr(getattr(win, "engine", None), "scene", None), "render", None)
    if rs is not None:
        return str(getattr(rs, "view", "AgX")), str(getattr(rs, "display", "sRGB"))
    return str(getattr(look, "view", "AgX")), "sRGB"


def build_scene(lives, look, colour, camera, width: int, height: int, gas: dict | None = None):
    """An orrunrender Scene of the traced fields ``lives`` (gl_field.LiveField) in ``colour`` (sRGB), lit by
    ``look``'s sun and world, with the simulated ``gas`` (the snapshot's gas volume) as a pyro volume: the film
    preview draws it (the real-time core has no volumes). Returns (scene, notes)."""
    from orrunrender.look import apply_look
    from orrunrender.scene import Material, Scene

    sc = Scene()
    sc.camera = scene_camera(camera, width, height)
    _, notes = apply_look(sc, look, names=[])
    w = getattr(look, "world", None)
    if w is not None and w.kind == "gradient":  # the renderer's worlds are constant for now: the sky's average
        avg = [(z + 2.0 * h + g) / 4.0 * w.strength for z, h, g in zip(w.zenith, w.horizon, w.ground, strict=True)]
        sc.environment = tuple(float(c) for c in avg)
        notes = [n for n in notes if "world" not in n] + ["gradient world: its average as a constant sky"]
    lin = tuple(float(c) ** 2.2 for c in colour)
    sc.materials = [Material(albedo=lin)]  # textured stores: their colour tiles replace it
    sets: dict[int, object] = {}  # one BrickSet a store, shared by its instances
    tiled = None  # the textured stores' material: Principled, whose colour, roughness and metal the tiles replace
    for i, live in enumerate(lives):
        parts = textured(live)
        if parts is None:
            sc.add_field(f"field{i}", brickset_from_store(live.store, tiles=False), material=0)
            continue
        for j, (st, m) in enumerate(parts):
            if id(st) not in sets:
                sets[id(st)] = brickset_from_store(st)
            if tiled is None:
                from orrunrender.principled import Principled

                tiled = sc.add_material(albedo=lin, name="tiles", bsdf=Principled())
            sc.add_field(f"field{i}.{j}", sets[id(st)], material=tiled, matrix=m)
    if gas is not None:
        from orrunrender.volume import pyro_volume

        sc.add_volume(pyro_volume(gas_grids(gas), float(gas.get("ambient", 293.15)), look=gas.get("look", "soot")))
        notes.append("smoke and fire: in the film preview once the view is still (not in the moving frames)")
    return sc, notes


def textured(live) -> list | None:
    """The textured stores (each with its local-to-world matrix) a traced field is drawn from, or None to draw
    its own bake. Made once per field."""
    f = getattr(live, "field", None)
    if f is None or not hasattr(f, "cached"):
        return None

    def make():
        from ...core.import_nodes import store_instances, textured_parts

        parts = textured_parts(f)
        if parts is None:
            return None
        return [x for st, m in parts for x in store_instances(st, m)]

    return f.cached(("textured_parts",), make)


class NtcBaker:
    """Bakes neural texture models for the stores Rendered wants neural (``ntc.model_for``: cached on disk by
    content), one at a time, each in its own process (``ntc_bake``: SlangPy holds Python's lock while it waits on
    the GPU, so a bake on a thread would stall the window). One baker serves the app (:func:`shared_baker`): a
    store is baked once however many views (or rebuilt devices) want it, and leaving Rendered doesn't stop a bake
    (the model is cached for next time); quitting does. Views keep drawing full textures meanwhile; each view's
    ``on_baked`` runs on the baker's thread when a model it wanted is in the cache. A store is baked from its
    saved folder (imports always have one); one only in memory is skipped."""

    def __init__(self):
        import atexit
        import threading

        self._lock = threading.Lock()
        self._queue: list[tuple[str, dict | None, list]] = []
        self._seen: set[tuple[str, str]] = set()
        self._running = False  # a thread is draining the queue (set and cleared under the lock)
        self.proc = None
        self.baked = 0
        self.errors: list[str] = []
        atexit.register(self.stop)  # a bake never outlives the app

    def want(self, stores, settings=None, on_baked=None) -> int:
        """Queue the stores not queued before (with these settings); returns how many bakes are pending."""
        import dataclasses
        import json
        import threading

        cfg = dataclasses.asdict(settings) if settings is not None else None
        with self._lock:
            for bs in stores:
                folder = getattr(bs, "source_folder", None)
                if folder is None:
                    self.errors.append("a store only in memory: no neural bake (save or import it)")
                    continue
                k = (str(folder), json.dumps(cfg, sort_keys=True))
                if k not in self._seen:
                    self._seen.add(k)
                    self._queue.append((str(folder), cfg, [on_baked] if on_baked else []))
            n = len(self._queue) + (1 if self._running else 0)
            if self._queue and not self._running:
                self._running = True
                threading.Thread(target=self._run, name="ntc-bake", daemon=True).start()
        return n

    def busy(self) -> bool:
        with self._lock:
            return self._running

    def stop(self) -> None:
        with self._lock:
            self._queue.clear()
        p = self.proc
        if p is not None and p.poll() is None:
            p.kill()

    def _run(self) -> None:
        import subprocess

        from . import ntc_bake

        while True:
            with self._lock:
                if not self._queue:
                    self._running = False  # under the lock: a want() after this starts a new thread
                    return
                folder, cfg, calls = self._queue.pop(0)
            self.proc = subprocess.Popen(ntc_bake.command(folder, cfg), stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, text=True)
            out, err = self.proc.communicate()
            if self.proc.returncode == 0:
                self.baked += 1
                for call in calls:
                    call()
            else:
                self.errors.append(f"{folder}: {(err or out).strip().splitlines()[-1:] or ['failed']}")


_BAKER: list[NtcBaker] = []


def shared_baker() -> NtcBaker:
    """The app's one neural texture baker."""
    if not _BAKER:
        _BAKER.append(NtcBaker())
    return _BAKER[0]


def bake_main(argv: list[str]) -> int:
    """``ntc_bake``'s body: bake the neural texture model of the store saved at ``argv[0]`` (settings JSON in
    ``argv[1]``) on this process's own GPU device, into the cache the renderer reads."""
    import json
    import sys

    from orrunrender.slang import backend
    from orrunrender.slang import ntc as NTC
    from orrunrender.slang.renderer import make_device

    from ...unified.bricks import open_store

    if not argv:
        print("usage: ntc_bake <store folder> [settings json]", file=sys.stderr)
        return 2
    settings = NTC.TrainSettings(**json.loads(argv[1])) if len(argv) > 1 and argv[1] else None
    bs = brickset_from_store(open_store(argv[0]))
    b = backend.pick()
    if not b.usable:
        print(f"no GPU: {b.reason}", file=sys.stderr)
        return 1
    dev = make_device("vulkan", luid=b.luid)
    try:
        m = NTC.model_for(bs, dev, settings)
    finally:
        dev.close()
    info = {k: v for k, v in m.info.items() if isinstance(v, (int, float, str))}
    print("NTC_BAKED " + json.dumps(info), flush=True)
    return 0


def film_command() -> list[str]:
    """The film preview's worker process: the app's own entry (components active; works frozen)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--filmpreview"]
    return [sys.executable, "-m", "orrunfx.app", "--filmpreview"]


def film_worker_main() -> int:
    from orrunrender.slang.film_preview import serve

    return serve()


def can_bake() -> bool:
    """Background neural bakes and the film preview run on hardware GPUs only (lavapipe: hours a store, minutes a
    film sample)."""
    try:
        from orrunrender.slang import backend

        return backend.pick().kind == "vulkan"
    except Exception:  # noqa: BLE001
        return False


class RenderedView:
    """The renderer for one viewport: made per set of stores, re-cameraed per frame. ``textures`` and
    ``texture_budget`` (bytes) pick the surface tiles' memory tier (the renderer's ``textures``); stores the
    renderer wants neural are baked in the background (``NtcBaker``) and the view made again when one is ready."""

    def __init__(self, device, textures: str = "auto", texture_budget: int | None = None, ntc_settings=None,
                 on_baked=None, results=None, film_preview: bool = True):
        self.dev = device
        self.film_preview = bool(film_preview)  # a still view refines into film mode (orrunrender film_preview.py)
        self.sv = None
        self.key = None
        self.notes: list[str] = []
        self.info = None
        self.textures = textures
        self.texture_budget = texture_budget
        self.ntc_settings = ntc_settings
        self.on_baked = on_baked  # called on the GUI thread (through ``results``, a UiResults) once a bake lands
        self.results = results  # UiResults: the bake thread's news reaches the window only through it
        self.baker: NtcBaker | None = None
        self._stale = False
        self._film_key = None  # what the film preview's whole-shot scene was made from (``_whole``)
        self._film_wait: tuple | None = None  # (key, since): a changed shot waiting to settle
        self.film_notes: list[str] = []
        self._gas_seen, self._gas_t = None, 0.0  # the newest gas frame and when it came (playback detection)

    def drop(self) -> None:
        if self.sv is not None:
            self.sv.close()  # the film preview's worker and device
        self.sv = None
        self.key = None

    def set_film_preview(self, on: bool) -> None:
        if bool(on) != self.film_preview:
            self.film_preview = bool(on)
            self.drop()

    def set_textures(self, textures: str, budget: int | None = None) -> None:
        if textures not in ("auto", "full", "neural"):
            raise ValueError(f"textures={textures!r}: one of auto, full, neural")
        if (textures, budget) != (self.textures, self.texture_budget):
            self.textures, self.texture_budget = textures, budget
            self.drop()

    def model_baked(self) -> None:
        """A background bake finished (bake thread): on the GUI thread, via UiResults, mark the view stale so
        the next frame makes it again (picking the model up) and call ``on_baked``. Without ``results`` (tests,
        headless), it runs inline."""
        if self.results is not None:
            self.results.post(self._baked)
        else:
            self._baked()

    def _baked(self) -> None:
        self._stale = True
        if self.on_baked is not None:
            self.on_baked()

    def _wants(self) -> None:
        """Hand the stores the renderer wanted neural (auto, over budget, no model yet) to the baker."""
        wanted = list(getattr(getattr(self.sv, "r", None), "ntc_wanted", ()) or ())
        if not wanted:
            return
        if not can_bake():
            self.notes.append(f"textures auto: {len(wanted)} prop(s) over the texture budget stay full (neural "
                              "bakes need a hardware GPU)")
            return
        self.baker = shared_baker()
        n = self.baker.want(wanted, self.ntc_settings, self.model_baked)
        if n:
            self.notes.append(f"textures auto: baking {n} neural texture model(s) in the background")

    def encode(self, enc, viewport, width: int, height: int):
        """Record the next path-traced frame of what ``viewport`` shows; returns its RGBA8 texture, or None when
        there is nothing the renderer can draw (no traced field)."""
        from orrunrender.slang.viewport import SlangViewport

        lives = [lv for lv in (viewport.traced_field(),) if lv is not None]
        whole = self.film_preview and can_bake()  # the still view's film preview: film mode on a hardware GPU
        shot = getattr(viewport, "snapshot", None) is not None  # the whole shot replaces the fields once settled
        if not lives and not shot:
            self.drop()
            return None
        look = viewport.render_look()
        colour = render_colour(viewport, look)
        gas = viewport.gas_volume() if hasattr(viewport, "gas_volume") else None
        # the objects themselves: a freed store's id can come back
        key = (*(lv.store for lv in lives), look, gas)
        same = self.key is not None and len(key) == len(self.key) and all(a is b for a, b in zip(key, self.key))
        if not same and self.sv is not None and self.key is not None and len(key) == len(self.key) and not self._stale \
                and all(a is b for a, b in zip(key[:-1], self.key[:-1])):
            # only the gas moved on: while frames keep coming (playback) keep the scene (rebuilding it each frame
            # would stall playback); take the gas once it has been still for a moment
            import time

            now = time.monotonic()
            if gas is not self._gas_seen:
                self._gas_seen, self._gas_t = gas, now
            same = now - self._gas_t < GAS_SETTLE_S
        if self._stale:
            self._stale, same = False, False
        if self.sv is None or not same:
            from .viewport import _rgb

            sc, self.notes = build_scene(lives, look, _rgb("geo.display"), viewport.camera, width, height, gas)
            kw = {"textures": self.textures, "texture_budget": self.texture_budget, "ntc_settings": self.ntc_settings}
            if self.sv is not None:
                self.sv.close()
            self.sv = None  # the old renderer's GPU memory goes before the new one's
            # film mode on lavapipe takes minutes a sample: hardware GPUs only
            film = {"command": film_command()} if whole else False
            self.sv = SlangViewport(sc, device=self.dev, warm=4, exposure=float(getattr(look, "exposure", 0.0)),
                                    view=colour[0], display=colour[1],
                                    renderer_kw=kw, film_preview=film)
            self.key = key
            self._colour = colour
            self._film_key = None
            self._wants()
        if colour != getattr(self, "_colour", None):  # Render Settings colour changed: only the display pass
            self.sv.set_view(colour[0], float(getattr(look, "exposure", 0.0)), colour[1])
            self._colour = colour
        self.sv.set_camera(scene_camera(viewport.camera, width, height))
        if shot:
            self._whole(viewport, width, height)
        self.info = self.sv.encode(enc)
        return self.sv.image_texture

    def _whole(self, viewport, width: int, height: int) -> None:
        """Rendered draws the whole shot (``orrunfx.render.orrun``: characters, cloth, boxes, sim output, smoke,
        every lamp, the gradient sky), as Render Image would, made again when the frame, what is shown or the Look
        changes and the change has held FILM_SETTLE_S (a camera move changes nothing here). The real-time core
        (the moving view) gets what it draws (``core_scene``: all but smoke and splats); the still view's film
        preview gets all of it."""
        from orrunrender.slang.renderer import core_scene

        from .. import final_render as FR
        from ...render import orrun as O

        snap = getattr(viewport, "snapshot", None)
        key = (snap, getattr(viewport, "overlay_field", None), getattr(viewport, "overlay_display", None),
               FR.render_look(viewport), frozenset(getattr(viewport, "hidden", ()) or ()), self.sv)
        if _same_key(self._film_key, key):
            self._film_wait = None
            return
        # the frame, what is shown or the Look changed: build once it has held FILM_SETTLE_S (playback, a drag in
        # the outliner or a scrub never build a scene a frame on the window's thread)
        now = time.monotonic()
        wait = self._film_wait
        if wait is None or not _same_key(wait[0], key):
            self._film_wait = (key, now)
            return
        if now - wait[1] < FILM_SETTLE_S:
            return
        self._film_wait = None
        self._film_key = key
        try:
            win = viewport.window() if callable(getattr(viewport, "window", None)) else None
            shot = FR.shot_from_view(viewport, getattr(win, "engine", None))  # the engine: baked smoke frames
            sc, notes = O.build_scene(shot, width, height)
        except Exception as e:  # noqa: BLE001 - the real-time frames stay; the notes say why
            self.film_notes = [f"the whole shot: {type(e).__name__}: {e}"]
            return
        if self.sv is None:
            return
        core, cut = core_scene(sc)
        try:
            self.sv.set_scene(core)
        except Exception as e:  # noqa: BLE001 - the core keeps the fields; the notes say why
            cut = [f"moving view of the whole shot: {type(e).__name__}: {e}"]
        self.film_notes = notes + cut
        self.sv.set_film_scene(sc)

    def converging(self) -> bool:
        """More frames to draw: the still view is still converging, the film preview is still refining or waits
        for the shown frame to settle."""
        if self.info is None:
            return False
        if self._film_wait is not None:
            return True
        if self.key is not None and self._gas_seen is not None and self._gas_seen is not self.key[-1]:
            return True  # a new gas frame waits to settle (encode takes it)
        return self.info.still_n < STILL_FRAMES or (not self.info.moving and self.sv is not None
                                                    and self.sv.film_busy())

    def frame_done(self, ms: float) -> None:
        if self.sv is not None:
            self.sv.frame_done(ms)


class SlangRendered:
    """What registers as Orrun Render's Rendered mode: the Vulkan viewport draws it itself."""

    def start(self, viewport) -> None:
        viewport.update()

    def stop(self, viewport) -> None:
        r = getattr(viewport, "_rendered", None)
        if r is not None:
            r.drop()
        viewport.update()


_REGISTERED = SlangRendered()


def register() -> bool:
    """Show the Rendered button when the Slang renderer can be imported (make_viewport calls this once the
    Vulkan view is the app's view). Another registered renderer is left alone. True when ours is registered."""
    from .. import view_modes as VM

    if VM.renderer() is not None:
        return VM.renderer() is _REGISTERED
    try:
        import orrunrender.slang.viewport  # noqa: F401
    except Exception:  # noqa: BLE001 - no renderer in this build: no Rendered button
        return False
    VM.register_renderer(_REGISTERED)
    return True


def _same_key(old, key) -> bool:
    """The film key's objects themselves (a freed one's id can come back); what is hidden (index 4) by value."""
    return old is not None and old[4] == key[4] and all(a is b for i, (a, b) in enumerate(zip(old, key)) if i != 4)
