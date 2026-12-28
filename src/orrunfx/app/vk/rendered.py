# SPDX-License-Identifier: GPL-3.0-or-later
"""Rendered: Orrastra Render's real-time path tracing in the Vulkan viewport (``orrunrender.slang.SlangViewport``:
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

import dataclasses
import logging
import math
import sys
import threading
import time

import numpy as np

from ...render.orrun import brickset_from_store, tile_channels, volume_grids  # noqa: F401 - Rendered's and the bakes' reader

FILM_SETTLE_S = 0.3  # a changed shot (frame, visibility, Look) waits this long before the film preview's rebuild
STILL_FRAMES = 256  # frames a still view keeps converging before the viewport stops asking for more
RISE_S = 0.004  # a frame waits so long for a coming renderer, which a thread of its own puts on the GPU ...
FIRST_RISE_S = 0.05  # ... and so long at first: a small change is up at once, without a word
GAS_SETTLE_S = 0.4  # new gas frames this close together (playback) keep the traced scene; it takes the gas once still


def scene_camera(camera, width: int, height: int):
    """The renderer's camera for the viewport's orbit camera (its fov is vertical; the renderer's horizontal)."""
    from orrunrender.scene import Camera

    if hasattr(camera, "pose"):
        return shot_camera(camera, width, height)
    eye = np.asarray(camera.eye(), float)
    hfov = 2.0 * math.atan(math.tan(0.5 * camera.fov) * width / max(1, height))
    out = Camera(position=tuple(eye), target=tuple(float(v) for v in camera.target), up=tuple(float(v) for v in camera.basis()[2]),
                 fov_deg=math.degrees(hfov), width=int(width), height=int(height))
    if camera.ortho:  # the moving frames see it from very far off, the still picture exactly
        from orrunrender.lens import CameraFilm

        out.shot = dataclasses.replace(out, film=CameraFilm(kind="orthographic", ortho_scale=width / camera.wide(max(1, height))))
    return out


def shot_camera(shot, width: int, height: int):
    """A scene's camera (app/shot_view.ShotCamera) filling the view, its frame inside it: the plain camera the moving frames
    draw with and, as ``shot``, the same view through the whole lens for the still picture."""
    from orrunrender.lens import CameraFilm
    from orrunrender.scene import Camera

    from ...render.orrun import ShotCamera as Shot, render_camera

    shot.centred = True  # the moving frames have no leaning camera: the lens's axis goes to the middle of the view
    shot.fit(width, height)
    x, y, fw, fh = shot.layout(width, height)
    eye, target, up = (tuple(float(v) for v in a) for a in (shot.eye(), shot.target, shot.basis()[2]))
    out = Camera(position=eye, target=target, up=up, width=int(width), height=int(height),
                 fov_deg=math.degrees(2.0 * math.atan(math.tan(0.5 * shot.fov) * width / max(1, height))))
    lens = dict(shot.lens)
    lens["shift_x"], lens["shift_y"] = shot.shift[0], shot.shift[1] * shot.size[1] / shot.size[0]
    fw, fh = max(1, round(fw)), max(1, round(fh))
    full = render_camera(Shot(eye, target, up, shot.frame_fov, lens), fw, fh)
    full.film = full.film or CameraFilm()
    full.film.region = (-round(x), -round(y), fw, fh)
    full.width, full.height = int(width), int(height)
    if full.film.kind != "perspective" or lens:
        out.shot = full
    return out


def gas_looks() -> dict:
    """orrunrender.volume.GAS_LOOKS (the viewport's gas pass reads Orrastra Render through this promoted module)."""
    from orrunrender.volume import GAS_LOOKS

    return GAS_LOOKS


def gas_media() -> dict:
    """orrunrender.volume.LOOK_MEDIUM: extinction per unit density and anisotropy of the looks that are not smoke."""
    from orrunrender.volume import LOOK_MEDIUM

    return LOOK_MEDIUM


def blackbody_table() -> np.ndarray:
    """Orrastra Render's blackbody table (rgb of luminance 1, norm per 20 K), built once."""
    from orrunrender import volume as RV

    if RV._BB is None:
        RV._BB = RV._bb_table()
    return RV._BB


gas_grids = volume_grids  # the snapshot's gas volume as orrunrender.volume grids (render/orrun.py)


def _looks(viewport) -> frozenset:
    """Every object's look, for a scene key (a set: those are compared by what is in them, all else by which object it is)."""
    from ...core.scene_objects import looks

    return frozenset(looks(getattr(getattr(viewport, "scene", None), "graph", None)))


def _window(viewport):
    return viewport.window() if callable(getattr(viewport, "window", None)) else None


def render_colour(viewport, look) -> tuple[str, str]:
    """The (view, display) Rendered shows: the scene's Render Settings colour, so the preview looks as the final
    will; the Look's view when the window has no scene."""
    win = _window(viewport)
    rs = getattr(getattr(getattr(win, "engine", None), "scene", None), "render", None)
    if rs is not None:
        return str(getattr(rs, "view", "AgX")), str(getattr(rs, "display", "sRGB"))
    return str(getattr(look, "view", "AgX")), "sRGB"


def night_sky():
    """orrunrender.night (Lit draws the final renderer's night sky through this promoted module)."""
    from orrunrender import night

    return night


def parts_pose(viewport, live) -> tuple | None:
    """Where Parts mode has an assembly's solids in the view, as a key can hold it: for each place of each solid None (as it
    stands), "" (not shown) or its 4x4 move's bytes. None when nothing is moved or hidden."""
    look = getattr(viewport, "parts_look", None)
    if look is None or live is None or not live.pieces:
        return None

    def one(who, part):
        got = look(live.node, who, part.kind, part.colour)
        return "" if got is None else None if got[1] is None else np.asarray(got[1], np.float64).tobytes()

    pose = tuple(tuple(one(who, part) for who in part.owners) for part in live.pieces)
    return pose if any(q is not None for part in pose for q in part) else None


def _add_parts(sc, live, i: int, sets: dict, own: bool = False, pose: tuple | None = None) -> None:
    """An assembly's solids, each at its place in its own material; ``i``: the material of a shape beside them,
    and of every solid when the node was given a look (``own``)."""
    from dataclasses import asdict

    from orrunrender.look import material_from_look

    from ...assembly.view import BOLT_LOOK, LOOKS
    from ...look import Look

    library = Look()

    made: dict[str, int] = {}
    for j, part in enumerate(live.pieces):
        st = part.live.store
        if id(st) not in sets:
            sets[id(st)] = brickset_from_store(st, tiles=False)
        name = "" if own else BOLT_LOOK if part.kind == "bolt" else LOOKS.get(part.material, part.material)
        if name and name not in made:
            m = library.material(name)
            if m is not None:
                sc.materials.append(material_from_look({**asdict(m), "name": name}))
                made[name] = len(sc.materials) - 1
        for k, M in enumerate(part.places):
            at = None if pose is None else pose[j][k]
            if at == "":
                continue
            if at is not None:
                M = np.frombuffer(at).reshape(4, 4) @ M
            sc.add_field(f"field{i}.{j}.{k}", sets[id(st)], material=made.get(name, i), matrix=M)


def build_scene(lives, look, colour, camera, width: int, height: int, gas: dict | None = None, poses: list | None = None):
    """An orrunrender Scene of the traced fields ``lives`` (field_store.LiveField) in ``colour`` (sRGB, or one for each), lit by
    ``look``'s sun and world (``colour`` may hold a look material's dict in place of a colour), with the simulated ``gas`` (the snapshot's gas volume) as a pyro volume: the film
    preview draws it (the real-time core has no volumes). Returns (scene, notes)."""
    from orrunrender.look import apply_look
    from orrunrender.scene import Material, Scene

    sc = Scene()
    sc.camera = scene_camera(camera, width, height)
    from ...look import Look
    from ...look.lighting import render_dict

    extra: list[str] = []
    if isinstance(look, Look):  # the scene's lighting: skies baked, HDRI names made paths (look/lighting.py)
        look, extra = render_dict(look)
    _, notes = apply_look(sc, look, names=[])
    notes = [*extra, *notes]
    each = list(colour) if len(colour) and not isinstance(colour[0], (int, float)) else [colour] * max(1, len(lives))
    from orrunrender.look import material_from_look

    sc.materials = [material_from_look(c) if isinstance(c, dict) else Material(albedo=tuple(float(x) ** 2.2 for x in c)) for c in each]
    lin = sc.materials[0].albedo  # textured stores: their colour tiles replace it
    sets: dict[int, object] = {}  # one BrickSet a store, shared by its instances
    skin = None  # the scanned skins' material
    tiled = None  # the textured stores' material: Principled, whose colour, roughness and metal the tiles replace
    for i, live in enumerate(lives):
        if live.pieces:
            _add_parts(sc, live, i, sets, own=isinstance(each[i], dict), pose=poses[i] if poses else None)
            continue
        parts = textured(live)
        if parts is None:
            sc.add_field(f"field{i}", brickset_from_store(live.store, tiles=False), material=i)
            continue
        for j, (st, m) in enumerate(parts):
            if id(st) not in sets:
                sets[id(st)] = brickset_from_store(st)
            from ...render.orrun import is_scan_skin, scan_skin_material

            if is_scan_skin(st):  # a scanned skin: the skin walk on its tiles (the final render also grows its hair)
                if skin is None:
                    skin = scan_skin_material(sc)
                sc.add_field(f"field{i}.{j}", sets[id(st)], material=skin, matrix=m)
                continue
            if tiled is None:
                from orrunrender.principled import Principled

                tiled = sc.add_material(albedo=lin, name="tiles", bsdf=Principled())
            sc.add_field(f"field{i}.{j}", sets[id(st)], material=tiled, matrix=m)
    if gas is not None:
        from orrunrender.volume import pyro_volume

        sc.add_volume(pyro_volume(gas_grids(gas), float(gas.get("ambient", 293.15)), look=gas.get("look", "soot"),
                                  fire=str(gas.get("fire", "flame")), drawn=gas))
        notes.append("smoke and fire: in the film preview once the view is still (not in the moving frames)")
    return sc, notes


def painted(live):
    """The paint a traced field shows (its Field Paint result, one object per stack), or None. A brush stroke keeps
    the shape's bricks, so the bricks alone don't say that the picture changed."""
    from ...fields.core.recipe import EXTERNALS

    f = getattr(live, "field", None)
    root = getattr(f, "nodes", {}).get(getattr(f, "root", None)) or {}
    shape = EXTERNALS.get(root.get("ref")) if root.get("kind") == "external" else None
    return shape if getattr(shape, "unpainted", None) is not None else None


def textured(live) -> list | None:
    """The textured stores (each with its local-to-world matrix) a traced field is drawn from, or None to draw
    its own bake. Made once per field."""
    f = getattr(live, "field", None)
    if f is None or not hasattr(f, "cached"):
        return None

    def make():
        from ...core.import_nodes import store_instances, textured_parts

        parts = textured_parts(f, ground=True)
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


def warm_command(kind: int, view: str, display: str) -> list[str]:
    """The program warmer's process (``orrunrender.slang.warm``, whose ``kind_of`` gives ``kind``): the app's own entry, like
    the film preview's."""
    head = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "orrunfx.app"]
    return [*head, "--warmrender", str(int(kind)), view, display]


def warm_main(argv: list[str]) -> int:
    from orrunrender.slang import warm

    return warm.main(argv)


WARM_TIMEOUT_S = 900.0  # a first compile that takes longer than this is given up on (Rendered then says so)


class _WarmRun:
    """One helper's run: ``done`` is set when it ended, ``error`` says why it failed (None: compiled)."""

    def __init__(self):
        self.done = threading.Event()
        self.error: str | None = None


class ProgramWarmer:
    """Has the real-time view's GPU programs compiled in a helper process, once a session for each kind of scene
    (texel or neural textures, terrain and rock surfaces) and colour view, before the window binds them. A first compile takes the driver
    seconds to minutes, and SlangPy holds Python's lock all through it: anywhere in this process it would stop the
    window, and Windows then offers to close the app (docs/plans/rendered-first-compile.md). The helper fills
    the shader cache, which keeps the compiled pipelines, so the window's compile afterwards is a short read."""

    def __init__(self):
        import atexit

        self._lock = threading.Lock()
        self._runs: dict[tuple, _WarmRun] = {}
        self._procs: list = []
        self.started = 0  # helper processes started (tests)
        self.made: dict[tuple, tuple[int, int]] = {}  # programs compiled so far, of how many
        atexit.register(self.stop)  # a compile never outlives the app

    def ready(self, key: tuple) -> bool:
        with self._lock:
            r = self._runs.get(key)
        return r is not None and r.done.is_set() and r.error is None

    def run(self, key: tuple) -> str | None:
        """Wait (on a worker thread, never the window's) until ``key``'s programs are compiled; None, or why they
        could not be. Views asking for the same programs share one helper; a failed one is tried again next time."""
        with self._lock:
            r = self._runs.get(key)
            mine = r is None or (r.done.is_set() and r.error is not None)
            if r is None or mine:
                r = self._runs[key] = _WarmRun()
        if mine:
            try:
                r.error = self._compile(key)
            except Exception as e:  # noqa: BLE001 - the window says why and stays Solid
                r.error = f"{type(e).__name__}: {e}"
            finally:
                r.done.set()
        r.done.wait()
        return r.error

    def any_ready(self) -> bool:
        """Some view's programs are compiled: the path tracer's own, by far the longest, are among them."""
        with self._lock:
            return any(r.done.is_set() and r.error is None for r in self._runs.values())

    def _compile(self, key: tuple) -> str | None:
        import subprocess

        from orrunrender.slang.renderer import worker_env

        p = subprocess.Popen(warm_command(*key), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=worker_env(), encoding="utf-8", errors="replace",
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with self._lock:
            self.started += 1
            self._procs.append(p)
        late = threading.Timer(WARM_TIMEOUT_S, p.kill)
        late.daemon = True
        late.start()
        t0, last = time.monotonic(), ""
        assert p.stdout is not None
        try:
            for line in p.stdout:
                word = line.split()
                if word[:1] == ["AT"] and len(word) == 3:
                    self.made[key] = (int(word[1]), int(word[2]))
                elif word:
                    last = line.strip()
            p.wait()
        finally:
            late.cancel()
            with self._lock:
                self._procs.remove(p)
        if p.returncode == 0:
            return None
        if time.monotonic() - t0 >= WARM_TIMEOUT_S:
            return f"not done after {WARM_TIMEOUT_S / 60:.0f} minutes"
        return last or f"exit code {p.returncode}"

    def stop(self) -> None:
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            if p.poll() is None:
                p.kill()


_WARMER: list[ProgramWarmer] = []


def shared_warmer() -> ProgramWarmer:
    """The app's one program warmer: what one view had compiled, every view has."""
    if not _WARMER:
        _WARMER.append(ProgramWarmer())
    return _WARMER[0]


def can_warm() -> bool:
    """A helper's compiles reach this process through the shader cache on hardware drivers; lavapipe's are made anew."""
    return can_bake()


def can_bake() -> bool:
    """Background neural bakes and the film preview run on hardware GPUs only (lavapipe: hours a store, minutes a
    film sample)."""
    try:
        from orrunrender.slang import backend

        return backend.pick().kind == "vulkan"
    except Exception:  # noqa: BLE001
        return False


PREP_KIND = "rendered-scene"  # UiResults kind of the scene preparations (newest wins)
MIN_FREE_MB = 1024.0  # GPU memory Rendered leaves free besides its scene's estimate (frames, programs, the driver)
VRAM_MARGIN = 2.5  # the scene's bytes times this: its upload, acceleration structures, caches and textures
FRAME_BYTES_PX = 160  # the real-time frame's targets, caches and denoiser buffers per pixel


def free_vram_mb(adapter: str | None = None) -> tuple[float, float] | None:
    """(free, total) MB of the GPU named ``adapter`` (or the only one), from ``nvidia-smi``; None where that can't
    tell (no NVIDIA tool, two GPUs and no name match). Runs a program: call it off the window's thread."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5.0,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                rows.append((parts[0], float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    named = [r for r in rows if adapter and r[0] and (r[0] in adapter or adapter in r[0])]
    pick = named[0] if named else (rows[0] if len(rows) == 1 else None)
    return None if pick is None else (pick[1], pick[2])


def scene_bytes(obj, depth: int = 6, seen: set | None = None) -> int:
    """Bytes of the arrays a scene holds (brick stores, meshes, tiles, volumes): what goes to the GPU."""
    seen = set() if seen is None else seen
    if depth < 0 or id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, bool)):
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        items = list(obj)
    elif hasattr(obj, "__dict__"):
        items = list(vars(obj).values())
    elif hasattr(obj, "__slots__"):
        items = [getattr(obj, k, None) for k in obj.__slots__]
    else:
        return 0
    return sum(scene_bytes(v, depth - 1, seen) for v in items)


def vram_shortfall(scene, width: int, height: int, adapter: str | None = None) -> str | None:
    """Why Rendered shouldn't start on this GPU now (too little free memory: other programs hold it), or None.
    ``ORRUNFX_RENDERED_VRAM_CHECK=0`` skips the check."""
    import os

    if os.environ.get("ORRUNFX_RENDERED_VRAM_CHECK") == "0":
        return None
    mem = free_vram_mb(adapter)
    if mem is None:
        return None
    free, total = mem
    need = scene_bytes(scene) * VRAM_MARGIN / 2**20 + width * height * FRAME_BYTES_PX / 2**20 + MIN_FREE_MB
    if free >= need:
        return None
    return (f"Rendered needs about {need / 1024:.1f} GB of GPU memory, but only {free / 1024:.1f} of "
            f"{total / 1024:.1f} GB is free: other programs hold the rest. Close them and choose Rendered again.")


class RenderedView:
    """The renderer for one viewport: made per set of stores, re-cameraed per frame. ``textures`` and
    ``texture_budget`` (bytes) pick the surface tiles' memory tier (the renderer's ``textures``); stores the
    renderer wants neural are baked in the background (``NtcBaker``) and the view made again when one is ready.

    The window never waits for a scene: with ``results`` (a UiResults, the app's case) a new scene is prepared on a
    worker thread (the fields' scene, or the whole shot with its liquid surface) and the GPU renderer is made from
    it on the window's thread once it lands, without waiting for the GPU (SlangPy holds Python's lock while it
    waits, so no GPU wait may run anywhere while the window should answer). Meanwhile the view draws Solid's look
    with ``status`` over it; ``cancel`` (Esc) or leaving Rendered drops the job. A scene too big for the GPU's free
    memory (``vram_shortfall``) or a renderer that fails to start leaves ``status`` saying why, and the view stays
    Solid's look until what it shows changes or Rendered is chosen again. ``sync`` (a film's frames, and
    tests without ``results``) builds inline instead."""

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
        self._new_model = False  # a bake landed: the next renderer is a new one, the one that is up can't take the model
        self.film_notes: list[str] = []
        self.status: str | None = None  # the line over the view while a scene is prepared, or why Rendered stopped
        self._colour: tuple = ()  # what the display pass was last given: view, display, exposure, colour settings
        self._want_colour = ("AgX", "sRGB")  # (view, display) the renderer runs in / should run in
        self.failed = None  # the key whose scene could not start (no retry until the shot changes or a new click)
        self._prep: dict | None = None  # the scene job in flight: {"job", "key", "t0"}
        # (key, scene, notes, shortfall, exposure, plan, packed): a prepared scene for the GPU; plan: its painted tiles, decoded;
        # packed: all of it, decoded and packed for a new renderer
        self._ready: tuple | None = None
        self._wait: tuple | None = None  # (key, since): a changed shot waiting to settle before it is prepared
        self._rising: tuple | None = None  # (renderer, key, notes): one being put on the GPU, a little every frame
        self._last: tuple | None = None  # (texture, camera): the picture that was up before it
        self.shows_last = False  # the view shows that picture
        self._film_kw: dict | None = None  # the texture settings the film preview's worker was started with
        self._at = (1, "Building the scene")  # the step of a first picture under way
        self._warming: tuple = ()  # the programs being compiled for it (ProgramWarmer's key)
        self.rest_until = 0.0  # (time.monotonic) no more frames of the still view until then
        self.retiled = 0  # scenes the renderer that was up took in place: only painted tiles changed
        self.prepared = 0  # scenes prepared off the window's thread (tests)

    def drop(self) -> None:
        self.cancel()
        if self.sv is not None:
            self.sv.release()  # the film preview's worker (returns at once) and device
        self.sv = None
        self._no_rising()
        self.key = None
        self.failed = None
        self.status = None

    def _no_rising(self) -> None:
        """Let go of a renderer that isn't up yet, and of the picture shown meanwhile."""
        rising, self._rising, self._last, self.shows_last = self._rising, None, None, False
        if rising is not None:
            rising[0].release()

    def cancel(self) -> None:
        """Drop the scene job in flight (its result is ignored when it lands)."""
        if self._prep is not None and self.results is not None:
            self.results.job(PREP_KIND)  # newer job id: the old one's post is dropped
        self._prep = None
        self._ready = None
        self._wait = None

    @property
    def preparing(self) -> bool:
        return self._prep is not None or self._rising is not None

    def progress(self) -> tuple[int, int, tuple[int, int, str]] | None:
        """While a first picture is made: what the step counts (done, of how many; 0, 0 when nothing) and the step (which, of
        how many, its name). None otherwise."""
        if self.sv is not None or not (self.preparing or self._ready is not None):
            return None
        k, name = self._at
        done, total = shared_warmer().made.get(self._warming, (0, 0)) if k == 2 else (0, 0)
        return done, total, (k, 3, name)

    @property
    def behind(self) -> bool:
        """What the view shows has changed and the renderer of that is not up yet."""
        return self._prep is not None or self._ready is not None or self._wait is not None or self._rising is not None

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
        self._stale = self._new_model = True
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

    # -- what to draw ----------------------------------------------------------------------------------------------
    def scene_spec(self, viewport, width: int, height: int):
        """(key, make, settle_s, exposure) for what ``viewport`` shows now, or None for nothing to draw. Read on the
        window's thread each frame (cheap); ``make()`` (window's thread, once a job starts) reads what the scene
        needs from the view and returns ``build``, which makes the scene, (scene, notes), on any thread. With a frame (a snapshot) or geometry, Rendered
        draws the whole shot (``orrunfx.render.orrun``: characters, cloth, boxes, sim output, smoke, every lamp,
        the gradient sky), as Render Image would; the real-time core takes what it can draw (``core_scene``: all
        but smoke and splats) and the still view's film preview all of it. With neither, the displayed fields."""
        snap = getattr(viewport, "snapshot", None)
        geometry = getattr(viewport, "overlay_display", None) is not None or bool(getattr(viewport, "overlay_effects", ()))
        if snap is not None or geometry:  # a scene with nothing simulated has no snapshot, but its meshes are drawn too
            from .. import final_render as FR

            from ...render.orrun import glare_of

            look = FR.render_look(viewport)
            glare = glare_of(getattr(getattr(getattr(_window(viewport), "engine", None), "scene", None), "render", None))
            preview = preview_of(viewport)
            options = render_options(viewport)
            key = ("shot", snap, getattr(viewport, "overlay_field", None), getattr(viewport, "overlay_display", None),
                   getattr(viewport, "overlay_effects", ()), tuple(getattr(viewport, "overlay_object_fields", ())),
                   frozenset((lv.node, parts_pose(viewport, lv)) for lv in (viewport.traced_field(), *getattr(viewport, "overlay_object_fields", ())) if lv is not None),
                   look, _looks(viewport), frozenset([preview]), frozenset(getattr(viewport, "unseen", ()) or ()), _settings(viewport),
                   frozenset([glare] if glare else ()), frozenset((k, options[k]) for k in (*LIGHT_PATHS, "floor")))

            def make():
                win = viewport.window() if callable(getattr(viewport, "window", None)) else None
                shot = FR.shot_from_view(viewport, getattr(win, "engine", None), fine=False)  # the engine: baked smoke frames
                shot.view = True

                def build():
                    from ...render import orrun as O

                    sc, notes = O.build_scene(shot, width, height)
                    sc.preview = preview
                    O.apply_options(sc, options)
                    sc.glare = glare  # the film preview's pictures get the final's glare
                    return sc, notes

                return build

            from ...weather.cover import adapted

            return key, make, FILM_SETTLE_S, float(getattr(adapted(look, snap), "exposure", 0.0) or 0.0)
        lives = [lv for lv in (viewport.traced_field(), *getattr(viewport, "overlay_object_fields", ())) if lv is not None]
        if not lives:
            return None
        look = viewport.render_look()
        gas = viewport.gas_volume() if hasattr(viewport, "gas_volume") else None
        poses = [parts_pose(viewport, lv) for lv in lives]
        key = ("fields", *(lv.store for lv in lives), *(frozenset(enumerate(p)) for p in poses if p is not None), *(painted(lv) for lv in lives), look, gas, _looks(viewport))

        def make():
            from .viewport import _rgb

            for lv in lives:
                textured(lv)  # the field's cache is filled here, on the window's thread
            colour, camera = [viewport.object_material(lv.node) or _rgb("geo.display") for lv in lives], copy_camera(viewport.camera)

            def build():
                return build_scene(lives, look, colour, camera, width, height, gas, poses)

            return build

        return key, make, GAS_SETTLE_S, float(getattr(look, "exposure", 0.0) or 0.0)

    def encode(self, enc, viewport, width: int, height: int, sync: bool = False):
        """Record the next path-traced frame of what ``viewport`` shows; returns its RGBA8 texture, or None when
        there is nothing to draw yet (no traced field, a scene still being prepared, or one that couldn't start:
        ``status`` says which). ``sync``: build a changed scene now, however long the window stops (a film's frames)."""
        sync = sync or self.results is None
        if sync and self.results is not None and self.sv is None and can_warm() and not shared_warmer().any_ready():
            sync = False  # a picture (Save's thumbnail, an agent's) shows what the view does: Solid, being prepared
        look = viewport.render_look() if hasattr(viewport, "render_look") else None
        colour = self._want_colour = render_colour(viewport, look)  # (view, display); _adopt starts the renderer in it
        spec = self.scene_spec(viewport, width, height)
        if spec is None:
            self.drop()
            return None
        key, make, settle, exposure = spec
        stroke = self.sv is not None and _only_paint(self.key, key)
        if stroke:
            settle = 0.0  # a brush stroke: shown at once
        changed = self.key is None or not _same_key(self.key, key) or self._stale
        if not changed and (self._prep or self._ready or self._wait):
            self.cancel()  # the shot is again the one that is up (hidden and shown, a frame on and back)
        if changed and not (self.failed is not None and _same_key(self.failed, key)):
            if sync:
                self.cancel()
                self._no_rising()
                self._stale = False
                self._adopt(key, *self._make(make(), width, height, fits=stroke), exposure)
            elif self._ready is not None and self._rising is None:
                ready, self._ready = self._ready, None
                self._stale = False
                self._adopt(*ready, soon=True)
            elif self._ready is None and self._prep is None or self._prep is not None and not (self._prep.get("compiling") or _same_key(self._prep["key"], key)):
                # while the programs compile (minutes) no other scene is built beside the waiting one, however often
                # the shot changes (playback); the latest is prepared once that one draws
                self._start(key, make, settle, width, height, exposure, fits=stroke)
        self.shows_last = False
        if self._rising is not None and not self._rise(3600.0 if sync else RISE_S):
            if self._last is None:
                return None
            tex, cam = self._last
            self.shows_last = cam == _camera_of(viewport, width, height)
            return tex if self.shows_last else None
        if self.sv is None:
            return None
        stops, grade = grade_of(viewport, render_options(viewport))
        if (*colour, exposure + stops, grade) != self._colour:  # colour or exposure changed: only the display pass
            from ...render.picture import grade_table

            self.sv.set_view(colour[0], exposure + stops, colour[1])
            self.sv.set_grade(grade_table(dict(grade)))
            self._colour = (*colour, exposure + stops, grade)
        cam = scene_camera(viewport.camera, width, height)
        if self.info is not None and not sync and time.monotonic() < self.rest_until and not self.sv.moves(cam):
            self.sv.rest()  # new paint is on its way: the GPU is for that, and the picture stays as it is
            return self.sv.image_texture
        self.sv.set_camera(cam)
        self.info = self.sv.encode(enc)
        return self.sv.image_texture

    def _rise(self, seconds: float) -> bool:
        """Put more of the coming renderer on the GPU, for about so long (window's thread). True when none is left to wait for."""
        assert self._rising is not None
        sv, key, notes = self._rising
        try:
            if not sv.advance(seconds):
                return False
        except Exception as e:  # noqa: BLE001 - out of GPU memory, a lost device: say so, don't crash
            self._no_rising()
            self._fail(key, f"Rendered could not start the renderer: {type(e).__name__}: {e}")
            return True
        self.sv, self._rising, self._last = sv, None, None
        self.status = None
        self._colour = ()
        self.film_notes = notes + list(getattr(sv, "cut", ()) or ())
        self._wants()
        return True

    def _renderer_kw(self, key) -> dict:
        return {"textures": self.textures, "texture_budget": self.texture_budget, "ntc_settings": self.ntc_settings,
                "room": any(_paint_in(x) is not None for x in key or ())}  # for a quick picture of the paint

    def _make(self, build, width: int, height: int, fits: bool = False):
        """(scene, notes, shortfall): the scene and whether the GPU has room for it. Runs on any thread.
        ``fits``: this scene's size is already on the GPU (only its paint changed), so nobody asks: asking runs a
        program, about 0.1 s of every brush stroke."""
        sc, notes = build()
        if fits:
            return sc, list(notes), None
        adapter = None
        try:
            adapter = self.dev.info.adapter_name if self.dev is not None else None
        except Exception:  # noqa: BLE001
            pass
        return sc, list(notes), vram_shortfall(sc, width, height, adapter)

    def _start(self, key, make, settle: float, width: int, height: int, exposure: float = 0.0,
               fits: bool = False) -> None:
        """Prepare ``key``'s scene on a worker thread. A shot that changed while a renderer is up waits ``settle``
        s of holding still first (playback, a scrub or a drag in the outliner never start a job a frame)."""
        now = time.monotonic()
        if (self.sv is not None or self._rising is not None) and settle > 0:
            w = self._wait
            if w is None or not _same_key(w[0], key):
                self._wait = (key, now)
                return
            if now - w[1] < settle:
                return
        self._wait = None
        try:
            build = make()
        except Exception as e:  # noqa: BLE001 - the window says why and stays Solid
            self._fail(key, f"Rendered could not read the shot: {type(e).__name__}: {e}")
            return
        res = self.results
        colour = self._want_colour
        assert res is not None, "background preparation needs a UiResults (encode builds inline without one)"
        job = res.job(PREP_KIND)
        self._prep = {"job": job, "key": key, "t0": now}
        if self.sv is None:
            self.status = "Preparing Rendered view: building the scene (Esc cancels)"
            self._at = (1, "Building the scene")

        up = self.sv if fits else None
        dev, kw = self.dev, self._renderer_kw(key)

        def run():
            plan = packed = None
            try:
                out = self._make(build, width, height, fits=fits)
                if up is not None and out[0] is not None:
                    try:
                        plan = up.plan_retile(out[0])
                    except Exception as e:  # noqa: BLE001 - only a head start: the window's thread does without
                        logging.getLogger(__name__).warning("Rendered: painted tiles not decoded ahead: %s", e)
                if out[2] is None and out[0] is not None and can_warm():
                    out = self._warmed(out, job, colour)
                if out[2] is None and out[0] is not None and dev is not None and kw["textures"] != "neural" and (
                        plan is None or plan[-1] is None) and not _quick(key):
                    from orrunrender.slang.viewport import SlangViewport

                    packed = SlangViewport.pack(out[0], dev, renderer_kw=kw)
            except Exception as e:  # noqa: BLE001 - the window says why and stays Solid
                out = (None, [], f"Rendered could not build the scene: {type(e).__name__}: {e}")
            res.post(self._prepared, job, key, *out, exposure, plan, packed, kind=PREP_KIND, job=job)

        threading.Thread(target=run, name="rendered-scene", daemon=True).start()

    def _warmed(self, out: tuple, job: int, colour: tuple[str, str]) -> tuple:
        """``out`` (``_make``'s) once the programs its renderer binds are compiled, by a helper process (worker
        thread): the window's first path-traced frame must not wait for the driver."""
        from orrunrender.slang.warm import colour_key, kind_of

        sc, notes, _ = out
        warmer = shared_warmer()
        key = (kind_of(sc, self.textures, self.texture_budget, self.ntc_settings), *colour_key(*colour))
        if not warmer.ready(key):
            assert self.results is not None
            self._warming = key
            self.results.post(self._say, "Preparing Rendered view: compiling for this graphics card, a minute or two the "
                              "first time. You can keep working; Esc cancels", kind=PREP_KIND, job=job)
        why = warmer.run(key)
        return out if why is None else (None, notes, f"Rendered could not compile the renderer: {why}")

    def _say(self, text: str) -> None:
        """A running scene job's status line (GUI thread, through UiResults)."""
        if self._prep is not None and self.sv is None:
            self._prep["compiling"] = True
            self._at = (2, "Getting its programs ready for this graphics card, a minute or two the first time")
            self.status = text
            if self.on_baked is not None:  # the viewport's update(): a frame to show it
                self.on_baked()

    def _prepared(self, job: int, key, sc, notes, shortfall, exposure: float = 0.0, plan=None, packed=None) -> None:
        """A scene job landed (GUI thread, through UiResults): the next frame makes its renderer."""
        if self._prep is None or self._prep["job"] != job:
            return
        self._prep = None
        self.prepared += 1
        self._ready = (key, sc, notes, shortfall, exposure, plan, packed)
        if self.on_baked is not None:  # the viewport's update(): a frame to pick it up
            self.on_baked()

    def _adopt(self, key, sc, notes, shortfall, exposure: float = 0.0, plan=None, packed=None, soon: bool = False) -> None:
        """Make the renderer for a prepared scene (window's thread), or say why not. One with ``packed`` goes onto the GPU a little
        every frame (``_rise``). ``soon``: a quick
        picture may be passed over, as the fine paint follows."""
        from orrunrender.slang.viewport import SlangViewport

        if shortfall is not None or sc is None:
            self._fail(key, shortfall or "Rendered could not build the scene")
            return
        whole = self.film_preview and can_bake()  # the still view's film preview: film mode on a hardware GPU
        kw = self._renderer_kw(key)
        if self.sv is not None and not self._new_model and self._retiled(sc, exposure, plan, not _quick(key)):
            self.key, self.failed, self.status = key, None, None
            self.notes = notes
            self.film_notes = notes + list(getattr(self.sv, "cut", ()) or ())
            return
        if soon and self.sv is not None and _quick(key):  # not worth a new renderer: the picture stays until the fine paint
            self.key, self.failed, self.status = key, None, None
            return
        film = {"command": film_command()} if whole else False
        if self.sv is not None:
            if whole and kw == self._film_kw:
                film = self.sv.take_film() or film
            if self.info is not None:
                self._last = (self.sv.image_texture, self.sv.drawn_camera)
            self.sv.close()
        old, self.sv = self.sv, None
        self._new_model = False
        self._film_kw = kw
        try:
            sv = SlangViewport(sc, device=self.dev, warm=4, exposure=exposure, view=self._want_colour[0], display=self._want_colour[1],
                               renderer_kw=kw, film_preview=film, wait=False, packed=packed, later=True, instead_of=old)
        except Exception as e:  # noqa: BLE001 - out of GPU memory, a lost device: say so, don't crash
            if old is not None:
                old.release()
            self._fail(key, f"Rendered could not start the renderer: {type(e).__name__}: {e}")
            return
        self.key, self.failed, self.notes, self.info = key, None, notes, None
        self.status = "Preparing Rendered view: putting the shot on the graphics card (Esc cancels)"
        self._at = (3, "Putting the shot on the graphics card")
        self._rising = (sv, key, notes)
        self._rise(FIRST_RISE_S)

    def _retiled(self, sc, exposure: float, plan=None, film: bool = True) -> bool:
        """The renderer that is up took ``sc``'s painted tiles (only the fields' surface tiles changed: a brush stroke,
        or a quick picture of all the paint). Anything it can't take, or a failure, is a new renderer's job. ``plan``: the
        tiles, decoded by the scene's thread."""
        sv = self.sv
        if sv is None:
            return False
        try:
            if not sv.retile(sc, plan=plan if plan is not None and plan[-1] is not None else None, film=film):
                return False
        except Exception as e:  # noqa: BLE001 - a new renderer draws it, or says why not
            logging.getLogger(__name__).warning("Rendered: painted tiles not taken in place: %s", e)
            return False
        sv.rf.exposure = float(exposure)
        self.retiled += 1
        return True

    def _fail(self, key, why: str) -> None:
        if self.sv is not None:
            self.sv.release()
        self.sv = None
        self.key = None
        self.failed = key
        self.status = why
        self.notes = [why]

    def converging(self) -> bool:
        """More frames to draw: the still view is still converging, the film preview is still refining, or a
        changed shot waits to settle."""
        if self._wait is not None or self._rising is not None:
            return True
        if self.info is None or self.sv is None:
            return False
        return self.info.still_n < STILL_FRAMES or (not self.info.moving and self.sv.film_busy())

    def moving_hits(self):
        """Where each pixel's camera ray landed (xyz, a buffer row by row) while the real-time frame shows, which has no
        effects; None once the film preview's picture is up."""
        if self.sv is None or self.info is None or self.info.film_spp:
            return None
        return self.sv.rf.rt_bufs["gb_pos"]

    def frame_done(self, ms: float) -> None:
        if self.sv is not None:
            self.sv.frame_done(ms)


def _camera_of(viewport, width: int, height: int) -> tuple:
    from orrunrender.slang.viewport import view_key

    return view_key(scene_camera(viewport.camera, width, height))


def copy_camera(camera):
    import copy

    return copy.copy(camera)


class SlangRendered:
    """What registers as Orrastra Render's Rendered mode: the Vulkan viewport draws it itself."""

    def start(self, viewport) -> None:
        viewport.update()

    def stop(self, viewport) -> None:
        r = getattr(viewport, "_rendered", None)
        if r is not None:
            r.drop()
        viewport.update()


_REGISTERED = SlangRendered()


def read_ahead(dev) -> threading.Thread | None:
    """Read Rendered's shader files while the app starts: the window can't draw meanwhile, and there is none to draw yet. Only for
    a graphics card: on a processor Rendered is not what the app starts with."""
    from orrunrender.slang import backend
    from orrunrender.slang.renderer import load_view_files

    if backend.pick().kind != "vulkan":
        return None

    def run() -> None:
        try:
            load_view_files(dev)
        except Exception:  # Rendered says so itself when it is asked for
            logging.getLogger(__name__).warning("Rendered's files were not read ahead", exc_info=True)

    thread = threading.Thread(target=run, name="rendered-ahead")  # (no daemon: the device must not close under it)
    thread.start()
    return thread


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


def _only_paint(old, key) -> bool:
    """Two scene keys that differ in nothing but the paint on their fields."""
    if old is None or key is None or len(old) != len(key) or old[0] != key[0]:
        return False
    return all(a is b or (isinstance(a, frozenset) and a == b) or (_paint_in(a) is not None and _paint_in(b) is not None)
               for a, b in zip(old, key, strict=True))


def _paint_in(x):
    """The paint a scene key's item shows (``painted``): the item itself, or a shot's traced field's."""
    return x if getattr(x, "unpainted", None) is not None else painted(x)


def _quick(key) -> bool:
    """Whether a scene key shows a quick picture of the paint (paint/quick.py), which the fine one follows."""
    return any((x := _paint_in(k)) is not None and x.ref.endswith("-quick") for k in key or ())


def render_options(viewport) -> dict:
    """Every render option of the window's scene."""
    from ...core import render_options as RO

    return RO.full(getattr(getattr(getattr(getattr(_window(viewport), "engine", None), "scene", None), "render", None), "options", None))


# the options that change how light travels: the ones render/orrun.py apply_options reads
LIGHT_PATHS = ("transparent", "transparent_glass", "glass_roughness", "bounces_diffuse", "bounces_glossy", "bounces_glass", "bounces_volume",
               "bounces_clear", "min_bounces", "reflective_caustics", "refractive_caustics", "filter_glossy", "light_threshold", "ao_bounces",
               "ao_distance", "ao_factor")


def grade_of(viewport, g: dict) -> tuple[float, tuple]:
    """(stops added by the film and the camera looked through, the colour settings that aren't at rest)."""
    from ...core import render_options as RO
    from ...render.picture import GRADES

    lens = (getattr(viewport.camera, "pose", None) or {}).get("lens") or {}
    slim = RO.slim(g)
    return math.log2(max(float(g["film_exposure"]), 1e-6)) + float(lens.get("exposure", 0.0)), tuple((k, slim[k]) for k in GRADES if k in slim)


def preview_of(viewport) -> tuple[int, bool]:
    """(the most samples of a still view, 0 for the usual; denoised) as Render Settings say."""
    g = render_options(viewport)
    return int(g["view_samples"]), bool(g["view_denoise"])


def _settings(viewport) -> frozenset:
    """The objects' small settings, by value: which rays see each of them is part of the picture."""
    import json

    from ...render.object_settings import RAYS, LIGHTS, props

    return frozenset((n, json.dumps({k: p[k] for k in (*RAYS, *LIGHTS) if k in p}, sort_keys=True)) for n, p in props(viewport.scene).items())


def _same_key(old, key) -> bool:
    """The keys' objects themselves (a freed one's id can come back); sets (what is hidden) by value."""
    if old is None or key is None or len(old) != len(key):
        return False
    return all((a == b) if isinstance(a, frozenset) else (a is b) for a, b in zip(old, key, strict=True))
