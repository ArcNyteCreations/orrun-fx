# SPDX-License-Identifier: GPL-3.0-or-later
"""Rendered: Orrun Render's real-time path tracing in the Vulkan viewport (``orrunrender.slang.SlangViewport``:
FR4 light caches on brick facings, a cached 1-spp frame and the denoiser while the view moves, converging when it
is still; FR5 brick levels of detail by footprint and a frame-time budget).

The scene handed to the renderer is built from what the viewport shows: the displayed field node's brick store
(its full bake, read as the renderer's ``BrickSet`` without a copy of the distances) in the display colour, the
scene's Look (sun and world; the renderer's Slang core has the sun only for now) and the viewport's camera.
The renderer is made again when the store changes (a new bake), and only re-cameraed when the view moves.

``register()`` makes the Rendered button appear (``view_modes.register_renderer``); ``make_viewport`` calls it when
the Vulkan viewport is the app's view.
"""

from __future__ import annotations

import math

import numpy as np

STILL_FRAMES = 256  # frames a still view keeps converging before the viewport stops asking for more


def brickset_from_store(store):
    """A U1 BrickStore (``orrunfx.unified.bricks``) as the renderer's ``orrunrender.field.BrickSet``: the same
    arrays (levels' coords, distances, sharp-edge records), no copies."""
    from orrunrender import field as F

    # U1 grids keep headroom below the object (top0 bricks at the top level, ~1000 level-0 bricks): moved to start
    # at 0, as the renderer packs brick coords in 10 bits a side. The shift is whole top-level bricks, so every
    # level's parent relation (level l + 1 brick i over 2i, 2i + 1) holds.
    top_l = len(store.levels) - 1
    t0 = np.asarray(store.top0 if getattr(store, "dense_top", False) else (0, 0, 0), np.int64)
    levels = []
    for i, lv in enumerate(store.levels):
        if lv.sdf is None:
            continue
        kw = {}
        if i == 0:
            ec, ep = getattr(lv, "edge_cell", None), getattr(lv, "edge_planes", None)
            if ec is not None and len(ec):
                kw = {"edge_cell": np.asarray(ec), "edge_planes": np.asarray(ep)}
        coord = np.asarray(lv.coord, np.int64) - t0 * (1 << (top_l - i))
        levels.append(F.BrickLevel(coord=coord.astype(np.int32), sdf=lv.sdf, **kw))
    origin = np.asarray(store.origin, np.float64) + t0 * (1 << top_l) * 8 * float(store.cell)
    top = ((0, 0, 0), tuple(int(v) for v in store.top)) if getattr(store, "dense_top", False) and any(store.top) \
        else None
    return F.BrickSet(cell=float(store.cell), origin=origin, levels=levels, band=float(store.band), top_box=top)


def scene_camera(camera, width: int, height: int):
    """The renderer's camera for the viewport's orbit camera (its fov is vertical; the renderer's horizontal)."""
    from orrunrender.scene import Camera

    eye = np.asarray(camera.eye(), float)
    hfov = 2.0 * math.atan(math.tan(0.5 * camera.fov) * width / max(1, height))
    return Camera(position=tuple(eye), target=tuple(float(v) for v in camera.target), up=(0.0, 0.0, 1.0),
                  fov_deg=math.degrees(hfov), width=int(width), height=int(height))


def build_scene(lives, look, colour, camera, width: int, height: int):
    """An orrunrender Scene of the traced fields ``lives`` (gl_field.LiveField) in ``colour`` (sRGB), lit by
    ``look``'s sun and world. Returns (scene, notes)."""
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
    suns = [la for la in sc.lamps if la.kind == "sun"]
    if len(suns) != len(sc.lamps):
        notes.append("point, spot and area lamps: not in the Slang renderer yet (sun only)")
    sc.lamps = suns
    lin = tuple(float(c) ** 2.2 for c in colour)
    sc.materials = [Material(albedo=lin)]
    for i, live in enumerate(lives):
        sc.add_field(f"field{i}", brickset_from_store(live.store), material=0)
    return sc, notes


class RenderedView:
    """The renderer for one viewport: made per set of stores, re-cameraed per frame."""

    def __init__(self, device):
        self.dev = device
        self.sv = None
        self.key = None
        self.notes: list[str] = []
        self.info = None

    def drop(self) -> None:
        self.sv = None
        self.key = None

    def encode(self, enc, viewport, width: int, height: int):
        """Record the next path-traced frame of what ``viewport`` shows; returns its RGBA8 texture, or None when
        there is nothing the renderer can draw (no traced field)."""
        from orrunrender.slang.viewport import SlangViewport

        lives = [lv for lv in (viewport.traced_field(),) if lv is not None]
        if not lives:
            self.drop()
            return None
        look = viewport.render_look()
        key = (*(lv.store for lv in lives), look)  # the objects themselves: a freed store's id can come back
        same = self.key is not None and len(key) == len(self.key) and all(a is b for a, b in zip(key, self.key))
        if self.sv is None or not same:
            from .viewport import _rgb

            sc, self.notes = build_scene(lives, look, _rgb("geo.display"), viewport.camera, width, height)
            self.sv = SlangViewport(sc, device=self.dev, warm=4, exposure=float(getattr(look, "exposure", 0.0)))
            self.key = key
        self.sv.set_camera(scene_camera(viewport.camera, width, height))
        self.info = self.sv.encode(enc)
        return self.sv.image_texture

    def converging(self) -> bool:
        return self.info is not None and self.info.still_n < STILL_FRAMES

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
