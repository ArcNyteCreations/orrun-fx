# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D viewport on Vulkan (Slang): the app's view of the scene, drawn in one GPU frame.

Same data API and controls as the GL and software viewports (``ViewportControls``): ``set_scene``,
``set_snapshot``, the view modes, tools, handles and picking. Every frame is recorded into the process's render
device (``VkSurfaceWidget``) and shown on a native swapchain, or read back where there is none:

- the raster layer (``raster.Raster``): backdrop, ground grid, rigid boxes and broken pieces, sheets, characters
  and cloth, particles, smoke and debris, the displayed node's mesh, its wires and points, handles,
  selection, seams and arrangement points, in each view mode's look (Solid with Studio / MatCap / Flat, Wire,
  X-ray, Heatmap, Color, Debug);
- field nodes traced from their brick stores in every mode (``shaders/field_view.slang``, the GL field pass's march);
- 2D overlays (Shader Check's names, the field tool's live dimensions) painted into one layer
  and composited in the same frame: Qt can't draw over the native window.

Nothing here talks to OpenGL; ``field_store`` provides only the CPU side (baking and packing brick stores).
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont

from .. import character_view as CV
from .. import cloth_view as ClothV
from .. import geo_overlay as O
from .. import matcap as MC
from .. import object_marks as MK
from .. import shader_check as SC
from .. import view_modes as VM
from ..stage.selection import sel_colour
from ..stage.paint import colour
from ..theme import TOKENS
from ..ready import Ready
from ..ui_results import UiResults
from ...solvers.weather import owner
from ...weather.falling import view_cone
from ..view_panes import HEAD
from ..viewport import OrbitCamera, ViewportControls, quat_to_matrix
from .geometry import CUBE_EDGES, cube, look_at, ortho, perspective
from .raster import OPAQUE, State, make_targets

if TYPE_CHECKING:
    from .raster import Raster
from .surface import VkSurfaceWidget
from .weather_view import WeatherView

LIGHT = (0.35, -0.5, 0.8)  # Solid and Debug: a fixed studio light
GHOST_VEIL = 0.78  # onion-skin skins: how much of the scene shows through
SHEET_METAL = (0.62, 0.64, 0.68)
def _gamma(rgb) -> tuple:
    """A linear colour as the display colour the shaders take (they linearise it again for Lit)."""
    return tuple(float(c) ** (1 / 2.2) for c in rgb[:3])


MOTTLE_SCALE = 0.03  # m: Lit's colour mottling of MPM surfaces (sand's damp and dry patches, mud's wet sheen)
MOTTLE_AMOUNT = 0.5  # how far towards the material's second colour the mottling goes
# Lit's water (the views don't refract: Rendered and film do): a clear blue-green, glossy (colour, second, roughness)
WATER_LOOK = ((0.30, 0.50, 0.60), (0.24, 0.44, 0.56), 0.05)
WOOD_CUT = (0.80, 0.64, 0.44)


def _rgb(token: str) -> tuple[float, float, float]:
    c = QColor(TOKENS[token])
    return c.redF(), c.greenF(), c.blueF()


class _AllBut:
    """The names left out while only ``kept`` is drawn: ``x in _AllBut(...)`` for every other name."""

    def __init__(self, kept: frozenset, away: frozenset):
        self.kept, self.away = kept, away

    def __contains__(self, name) -> bool:
        return name in self.away or name not in self.kept


class VulkanViewport(ViewportControls, VkSurfaceWidget):
    """Drop-in replacement for the GL viewport, drawn with Vulkan."""

    draws_outline = True  # the selected object has its line in the picture: no brackets round it (stage/editbox.py)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.textures, self.texture_budget = "auto", 2048 << 20  # Preferences > Viewport > Surface Textures
        self.film_preview = True  # Preferences > Viewport > Film Preview When Still
        self._picture = False  # drawing a picture that was asked for: all of it is worked out before it is drawn
        self.slow = Ready(self, self.update)
        self._bake_results = UiResults(self, "texture-bakes")  # background neural bakes report through it
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.camera = OrbitCamera()
        self.snapshot = None
        self.scene = None
        self.selected: str | None = None
        self._init_controls()
        self.ready = True  # the device is made with the first frame; a failure there falls back (make_viewport)
        self.error: str | None = None
        self.film = True  # Lit: the film pass (film.py), made with the first Lit frame
        self._drawn_look = "solid"  # the last view mode that had all its programs
        self._film_pass = None
        self._sheet_fine = None  # windows' own finer picture (_draw_light_sheets)
        self._gas_vol_pass = None
        self.weather_view = WeatherView(self)
        self._look = None
        self._film = None  # (program, roughness, metallic, linear base) while the Lit pass draws the scene
        self.field_pass = True  # the field view traces bricks on this GPU (field_store's packing on the CPU)
        self._drag = None
        self._raster: Raster | None = None
        self._targets: tuple | None = None
        self._normals: dict = {}
        self._cube = cube()
        self._sphere = SC.uv_sphere()
        self._mesh_state = OPAQUE
        self._edges_only = False
        self._veil_flat = False
        self._veil = 0.0
        self._overlay_tex = None
        self.film_look = {"msaa": 4, "shadow_size": 2048}
        self._warmed = False

    # -- the data API (same as the other viewports) ----------------------------------------------------------------
    def set_scene(self, scene) -> None:
        self.scene = scene
        if scene is not None and scene.tank is not None:
            if self.camera.frame(scene.tank.lo, scene.tank.hi):
                self._framed()
        self.update()

    def set_snapshot(self, snap) -> None:
        self.snapshot = snap
        self.update()

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)

    def set_film_quality(self, msaa: int | None = None, shadow: int | None = None) -> None:
        """Preferences > Viewport: MSAA samples and shadow map size for Lit."""
        if msaa is not None:
            self.film_look["msaa"] = int(msaa)
        if shadow is not None:
            self.film_look["shadow_size"] = int(shadow)
        self.update()

    def set_textures(self, textures: str, budget: int | None = None) -> None:
        """Preferences > Viewport: Rendered's surface texture tier ("auto", "full" or "neural") and the bytes of
        texel tiles auto allows before it goes neural."""
        if textures not in ("auto", "full", "neural"):
            raise ValueError(f"textures={textures!r}: one of auto, full, neural")
        self.textures, self.texture_budget = textures, budget
        for r in self._renderers():
            r.set_textures(textures, budget)
        self.update()

    def set_film_preview(self, on: bool) -> None:
        """Preferences > Viewport: a still Rendered view refines into film mode's denoised picture."""
        self.film_preview = bool(on)
        for r in self._renderers():
            r.set_film_preview(self.film_preview)
        self.update()

    def _renderers(self) -> list:
        """The renderer of each view that is in Rendered."""
        return [r for r in (self._rendered if v is self.view_now else v._rendered for v in self.view_list) if r is not None]

    def device_lost(self) -> None:
        self._sheet_fine = None
        self._film_pass = None
        self._gas_vol_pass = None
        self.weather_view.device_lost()
        self._rendered = None  # rendered.RenderedView while a view is in Rendered (Orrastra Render's path tracing)
        for v in self.view_list:
            v._rendered = None
        self._raster = None
        self._targets = None
        self._overlay_tex = None
        self._text = None
        self._fx_tmp = self._camera_fx_pass = self._mask = None

    def warm_shapes(self) -> bool:
        """Draw a cube that is selected into a small picture nobody sees, so the programs a first shape needs are made while
        the app opens: each takes seconds on a slow PC, and the window took no clicks meanwhile (bots 12-27). False: a shape
        is already there, or this view draws no fields."""
        if self._warmed or self.overlay_field is not None or self.shading == "rendered" or self._raster is None:
            return False
        self._warmed = True
        from ...fields.model import FieldModel
        from ..field_store import live_field

        name = "a first shape"
        live = live_field(name, FieldModel({"box": {"kind": "box", "size": [1.0, 1.0, 1.0], "round": 0.0}}, "box"), False)
        kept = self._targets, self._mask, self.outlined, self.outlined_each, self._frame_scale
        self._targets = self._mask = None
        self.overlay_field, self.outlined, self.outlined_each = live, frozenset((name,)), (frozenset((name,)),)
        try:
            enc = self.device.create_command_encoder()
            self.encode_frame(enc, 96, 64)
            self.device.submit_command_buffer(enc.finish())
            self.device.wait()
        finally:
            self.overlay_field = None
            self._targets, self._mask, self.outlined, self.outlined_each, self._frame_scale = kept
            self.raster.frame_done()
            self.update()
        return True

    # -- the frame -----------------------------------------------------------------------------------------------
    @property
    def raster(self) -> Raster:
        """The raster passes (made by the first frame; every draw helper runs inside a frame)."""
        assert self._raster is not None, "drawn outside a frame"
        return self._raster

    @property
    def targets(self) -> tuple:
        """This frame's (colour, normal, depth) targets."""
        assert self._targets is not None, "drawn outside a frame"
        return self._targets

    def encode_frame(self, enc, width: int, height: int):
        from .raster import Raster

        if self._raster is None:
            self._raster = Raster(self.device)
        R = self.raster
        if self._targets is None or (self._targets[0].width, self._targets[0].height) != (width, height):
            self._targets = make_targets(self.device, width, height)
        col, nrm, dep = self._targets
        R.begin(enc, col, nrm, dep)
        self._frame_scale = width / max(1, self.width())  # device pixels per logical pixel in this frame
        k = self._frame_scale
        self.frame_look = self._look_now()
        try:
            for v in self.each_view():
                self._paint_view(enc, k, height, whole=v.rect is None)
        finally:
            self.pane_y, self.frame_look = 0, None
        R.set_viewport(0, width)
        R.end()
        self._paint_2d(enc, col, width)
        self._last_raster = R
        return col

    def _paint_view(self, enc, k: float, height: int, whole: bool) -> None:
        """The live view, or Compare's two halves of it."""
        R, (col, nrm, dep) = self.raster, self.targets
        main = self.camera
        if self.looking_through():
            main.centred = False
        x, y, w, h = self.view_rect()
        self.pane_y, ph = (0, height) if whole else (round(y * k), max(1, round(h * k)))
        if self.shading == "rendered" and self._paint_rendered(enc, round(x * k), max(1, round(w * k)), ph):
            return
        try:
            for x0, _y, w, _h, cam in self.panes():
                px0, pw = round(x0 * k), max(1, round(w * k))
                eyes = cam.eyes() if hasattr(cam, "eyes") else ()
                if eyes:  # red cyan glasses: the left eye's picture, then the right one's, then both in one
                    self.camera = eyes[0]
                    self._paint_pane(enc, px0, pw, ph)
                    R.end()
                    left = self._glasses().keep(enc, col)
                    R.begin_targets(enc, [col, nrm], dep, load=True, clear_depth=True)
                    cam = eyes[1]
                self.camera = cam
                self._paint_pane(enc, px0, pw, ph)
                if eyes:
                    R.end()
                    self._glasses().both_eyes(enc, col, left, (px0, self.pane_y, pw, ph))
                    R.begin(enc, col, nrm, dep, load=True)
        finally:
            self.camera = main

    def _paint_pane(self, enc, x0: int, w: int, h: int) -> None:
        """A view mode whose programs are still being made waits for them, and Lit for its sky's light: until then the pane keeps
        the look it had."""
        want = self.shading
        if self.raster.programs.ready(want) and (want != "lit" or self._drawn_look == "lit" or self._sky_light() is not None):
            self._drawn_look = want
        self.shading = self._drawn_look
        try:
            self._paint_look(enc, x0, w, h)
        finally:
            self.shading = want

    def _paint_look(self, enc, x0: int, w: int, h: int) -> None:
        self.raster.set_viewport(x0, w, self.pane_y, h)
        if self.shading == "lit":
            self._paint_lit(enc, x0, w, h)
            return
        vp, eye = self._paint_opaque(w, h)
        if self.shading == "solid" and (self.cavity or self.outline):
            self._solid_fx(enc, x0, w, h)
        self._camera_fx(enc, x0, w, h)
        self._draw_pictures("back", "default")
        self._paint_grid()  # under the smoke: the gas composites over the floor's grid
        self._gas_flat(enc, x0, w, h)
        self._paint_overlays(vp, eye, w, h)

    def _glasses(self):
        from .camera_fx import CameraFx

        fx = getattr(self, "_camera_fx_pass", None)
        if fx is None:
            fx = self._camera_fx_pass = CameraFx(self.device)
        return fx

    def frame_done(self, ms: float) -> None:
        if self._raster is not None:
            self.raster.frame_done()
        for _v in self.each_view():
            if self._rendered is not None and self.shading == "rendered":
                self._rendered.frame_done(ms)
        self.painted()

    def render_to_image(self, width=None, height=None, chrome: bool = False):
        self._picture = True  # a picture asked for: nothing on its way is left out, but a changed Rendered shot only with `settle_pictures`
        try:
            img = super().render_to_image(width, height, chrome)
        finally:
            self._picture = False
        if self._raster is not None:
            self.raster.frame_done()
        return img

    def _camera(self, w, h):
        cam = self.camera
        eye = cam.eye()
        near, far = max(cam.distance * 0.01, 1e-3), cam.distance * 50
        far = max(far, 1.1 * self.weather_view.far(eye))  # (clouds are kilometres off)
        if cam.ortho:
            near, far = cam.back() - cam.DEEP * cam.distance, max(cam.back() + cam.DEEP * cam.distance, far)
            tall = cam.distance * math.tan(0.5 * cam.angle)
            return eye, look_at(eye, cam.target, tuple(cam.basis()[2])), ortho(-tall * w / h, tall * w / h, -tall, tall, near, far), near, far
        shot = hasattr(cam, "off_centre")  # a scene's camera (app/shot_view.py): it leans, and its picture may sit off the middle
        ox, oy = cam.off_centre(w, h) if shot else (0.0, 0.0)
        proj = perspective(cam.fov, w / h, near, far)
        proj[0, 2], proj[1, 2] = -ox, -oy
        return eye, look_at(eye, cam.target, tuple(cam.basis()[2])), proj, near, far

    def _solid_fx(self, enc, x0: int, w: int, h: int) -> None:
        """Solid's cavity and outline (shaders/solid_fx.slang) over this view's opaque scene: the raster pass is
        ended, the frame run through the pass, and begun again loading what is there."""
        import slangpy as spy


        R = self.raster
        col, nrm, dep = self.targets
        kernel = R.programs.get(("compute", "solid_fx.slang", "solid_fx"))
        if kernel is None:
            return
        R.end()
        tmp = getattr(self, "_fx_tmp", None)
        if tmp is None or (tmp.width, tmp.height) != (col.width, col.height):
            U = spy.TextureUsage
            tmp = self._fx_tmp = self.device.create_texture(
                format=col.format, width=col.width, height=col.height,
                usage=U.unordered_access | U.shader_resource | U.copy_source | U.copy_destination | U.render_target)
        enc.blit(tmp, col)
        cam = self.camera
        near, far, flat = max(cam.distance * 0.01, 1e-3), cam.distance * 50, 0.0
        if cam.ortho:
            near, far = (v - cam.back() for v in self._camera(w, h)[3:])
            flat = float(cam.distance)
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(kernel.pipeline))
            x = cur["X"]
            for k, v in {"color": col, "normal": nrm, "depth": dep, "dst": tmp, "view": spy.int4(x0, self.pane_y, w, h),
                         "outline_color": spy.float4(*_rgb("vp.outline"), 0.85),
                         "px": float(getattr(self, "_frame_scale", 1.0)), "near": near, "far": far, "cavity": int(bool(self.cavity)), "ridge": float(self.cavity_ridge),
                         "valley": float(self.cavity_valley), "outline": int(bool(self.outline)), "flat": flat}.items():
                x[k] = v
            cp.dispatch([w, h, 1])
        enc.blit(col, tmp)
        R.begin(enc, col, nrm, dep, load=True)
        R.set_viewport(x0, w, self.pane_y, h)

    def _lighting(self) -> int:
        mode = {"studio": 0, "matcap": 1, "flat": 2}.get(self.solid_light, 0) if self.shading == "solid" else 0
        if self.shading in ("wire", "color"):
            mode = 2
        return mode

    def _paint_opaque(self, w, h):
        """Backdrop and everything solid; returns (view-projection, eye) for the overlays."""
        R = self.raster
        eye, view, proj, _, _ = self._camera(w, h)
        lighting = self._lighting()
        if lighting == 1:
            R.matcap(self.matcap, MC.image(self.matcap))
        R.set_camera(view, proj, eye, LIGHT, lighting=lighting, tint=1.0 if self.matcap_tint else 0.0,
                     heat=VM.VIRIDIS)
        vp = R.view_proj
        self._vp, self._view_px = vp, (w, h)
        R.backdrop(_rgb("vp.top"), _rgb("vp.bottom"))
        light = np.array(LIGHT)
        mode = self.shading
        if mode == "xray":
            see = State(blend=True, depth_test=False, depth_write=False)
            try:
                self._edges_only = True
                self._mesh_state = State(blend=True, depth_test=False, depth_write=False, wire=True)
                self._set_veil(1.0 - VM.XRAY_EDGE_ALPHA, flat=True)
                self._paint_meshes(vp, eye, light)
                self._edges_only = False
                self._mesh_state = see
                self._set_veil(1.0 - VM.XRAY_ALPHA, flat=False)
                self._paint_meshes(vp, eye, light)
                self._paint_points(view, proj, vp, eye, light)
            finally:
                self._edges_only = False
                self._mesh_state = OPAQUE
                self._set_veil(0.0, flat=False)
        elif mode == "wire":
            try:
                self._edges_only = True
                self._mesh_state = State(wire=True)
                self._paint_meshes(vp, eye, light)
            finally:
                self._edges_only = False
                self._mesh_state = OPAQUE
            self._paint_points(view, proj, vp, eye, light)
        else:
            self._paint_meshes(vp, eye, light)
            self._paint_points(view, proj, vp, eye, light)
        return vp, eye

    def _paint_meshes(self, vp, eye, light):
        self._draw_boxes()
        self._draw_pieces()
        self._draw_joints()
        self._draw_rebar()
        self._draw_sheets()
        self._draw_seas()
        self._draw_characters()
        self._draw_cloth()
        self._draw_shader_check()
        self._draw_overlay_faces()
        self._draw_mpm_surfaces()

    def _paint_points(self, view, proj, vp, eye, light):
        if self.show_particles:
            self._draw_particles(view, light)
            self._draw_mpm(view, light)
            self._draw_gas(view, light)
        self._draw_sand_grains(view, light)  # (part of the material's look, not its particles)
        self._draw_debris(view, light)

    def _set_veil(self, veil: float, flat: bool) -> None:
        self._veil, self._veil_flat = veil, flat

    def _colour(self, rgb, kind: str | None = None, name: str | None = None, selected: bool = False,
                dim: float = 1.0):
        """A mesh's colour in the current view mode (the GL view's ``_base``); Lit keeps every object's own."""
        if self._film is not None:
            return rgb
        if self._veil_flat:
            return VM.wire_colour()
        if kind is not None:
            c = self.mode_colour(kind, name)
            if c is not None:
                if selected and self.shading == "heatmap":
                    c = tuple(0.72 * x + 0.28 * a for x, a in zip(c, _rgb("active"), strict=True))
                return tuple(dim * x for x in c)
        return rgb

    def _own_colours(self, kind: str, name: str) -> bool:
        """Whether the view mode shows an object in colours of its own (Solid and Lit do). Never one displayed as Solid."""
        if MK.solid(self.scene, name):
            return False
        return self._film is not None or not (self._veil_flat or self.mode_colour(kind, name) is not None)

    def _model_heat(self, key: str, verts) -> tuple[np.ndarray, tuple[float, float]] | None:
        """Heatmap's temperature per vertex of a model (world-space ``verts``) and the scale, or None."""
        if self.shading != "heatmap" or self.heat_quantity != "temperature" or self.snapshot is None:
            return None
        got = getattr(self.snapshot, "thermal", {}).get(key)
        vals, rng = self.heat()
        if got is None or rng is None or "model:" + key not in vals:
            return None
        from ... import thermal as T

        return T.vertex_values(np.asarray(verts), got[0], vals["model:" + key]).astype(np.float32), rng

    def _mesh(self, pos, nrm, idx=None, *, base, state=None, veil=None, keep=None, rough=None, metallic=None,
              linear=False, thermal=None, **kw):
        if thermal is not None and self._film is None:  # (key, world vertices): Heatmap > Temperature per vertex
            h = self._model_heat(*thermal)
            if h is not None:
                kw["inside"], kw["heat"] = h[0], h[1]
        if self._film is not None:  # Lit: the film's program (shadow depth or PBR) with this surface's material
            prog, st, r0, m0 = self._film
            kw.pop("inside", None)
            self.raster.mesh(pos, nrm, idx, base=base, state=st, keep=keep, prog=prog,
                              extra=(float(rough if rough is not None else r0),
                                     float(metallic if metallic is not None else m0), float(linear), 0.0), **kw)
            return
        st = state or self._mesh_state
        self.raster.mesh(pos, nrm, idx, base=base, veil=self._veil if veil is None else veil, state=st,
                          flat=self._veil_flat, keep=keep, **kw)

    def _vertex_normals(self, key, pts, tris):
        got = self._normals.get(key)
        if got is None or got[0] is not pts:
            got = (pts, CV.vertex_normals(np.ascontiguousarray(pts, np.float32), tris))
            self._normals[key] = got
        return got[1]

    def _paint_grid(self):
        """The floor grid: blended over the opaque scene, depth-tested against it."""
        R, cam = self.raster, self.camera
        if self.show_grid and not self.own_ground():
            R.grid(cam.target, max(4.0, cam.distance * 4), _rgb("vp.grid"), _rgb("vp.grid.major"),
                   max(1.5, cam.distance * 1.2), cam.facing_axis(), cam.basis()[0] * cam.distance * (cam.DEEP - 5.0),
                   10.0 ** math.floor(math.log10(max(cam.distance, 1e-4) * 0.08)) if cam.ortho else 0.1)

    def _paint_overlays(self, vp, eye, w, h):
        """Tank, selection, wires and handles: blended on top, depth-tested against the opaque scene (the grid is
        drawn before the smoke: _paint_grid)."""
        if self.show_tank:
            self._draw_tank()
        if self.show_outline:
            self._draw_selection()
        self._draw_ghosts()
        self._draw_overlay_lines()
        self._draw_seam_lines()
        self._draw_arrange_points()
        self._draw_cameras()
        self._draw_handles()

    def _draw_pictures(self, *depths: str) -> None:
        """The reference pictures (app/reference_view.py) of these depths."""
        if self.plain:
            return
        for d in depths:
            for k, corners, show in self.pictures(self.camera, d):
                self.raster.picture(k, show.image, corners, show.opacity, d)

    def _pictures_in_rendered(self, enc, x0: int, width: int, height: int) -> None:
        """Rendered leaves no depth: the scene is drawn once more, unseen, for the pictures it hides."""
        import slangpy as spy

        if self.plain or not (self.pictures(self.camera, "default") or self.pictures(self.camera, "back")):
            return
        R, (col, nrm, dep) = self.raster, self.targets
        away = getattr(self, "_unseen_target", None)
        if away is None or (away.width, away.height) != (col.width, col.height):
            away = self._unseen_target = self.device.create_texture(format=col.format, width=col.width, height=col.height,
                                                                    usage=spy.TextureUsage.render_target)
        R.end()
        at = (x0, width, self.pane_y, height)
        R.begin(enc, away, nrm, dep)
        R.set_viewport(*at)
        self._paint_opaque(width, height)
        R.end()
        R.begin(enc, col, nrm, dep, load=True)
        R.set_viewport(*at)
        self._draw_pictures("back", "default")
        R.end()
        R.begin_targets(enc, [col, nrm], dep, load=True, clear_depth=True)
        R.set_viewport(*at)

    def _draw_cameras(self) -> None:
        """The scene's cameras as wires, their focus and the path of the one in use (app/shot_view.py)."""
        self._draw_pictures("front")
        with self._in_the_clear():
            for pts, tone, alpha in self.camera_lines():
                self._lines(pts, (*_rgb(tone), alpha))
        self._draw_marks()

    def _draw_marks(self) -> None:
        """What the objects' display settings add (app/object_marks.py): those in front of everything first, then the lines."""
        for name, pts, tris in MK.in_front(self.scene, self.snapshot, self.unseen):
            kind = self._kind_of_mark(name)
            nrm = self._vertex_normals("front:" + name, pts, tris)
            base = self._colour(_rgb(kind[1]), kind[0], name)
            blend = self._mesh_state.blend
            for st in (State(depth_func="always", blend=blend, normals=False), State(depth_func="less_equal", blend=blend, normals=False)):  # its own nearest side wins the second time
                self.raster.mesh(np.ascontiguousarray(pts, np.float32), nrm, np.ascontiguousarray(tris, np.uint32), base=base, veil=self._veil,
                                 state=st, flat=self._veil_flat)
        for pts, tone, alpha, deep in self.object_marks():
            self._lines(pts, (*_rgb(tone), alpha), depth=deep)

    def _kind_of_mark(self, name: str) -> tuple[str, str]:
        """(its kind in the colour modes, its colour in Solid)."""
        if name in self.characters():
            return "character", "char.clay"
        if name in self.cloth():
            return "cloth", "text.dim"
        return "rigid", "solver.rigid"

    def _camera_fx(self, enc, x0: int, w: int, h: int) -> None:
        """Looking through a camera: its background picture, what is sharp, a quick depth of field (shaders/camera_fx.slang)."""
        cam = self.camera
        g = getattr(cam, "view", None)
        if g is None:
            return
        picture = self.camera_picture()
        if picture is None and g["sharp"] == "off":
            return
        fx = self._glasses()
        R = self.raster
        col, nrm, dep = self.targets
        R.end()
        fx.draw(enc, cam, col, dep, (x0, self.pane_y, w, h), max(cam.distance * 0.01, 1e-3), self._camera(w, h)[4], picture)
        R.begin(enc, col, nrm, dep, load=True)
        R.set_viewport(x0, w, self.pane_y, h)

    # -- lines ---------------------------------------------------------------------------------------------------
    def _lines(self, pts, rgba, depth=True):
        self.raster.lines(np.asarray(pts, np.float32), rgba, width=1.0, depth=depth)

    def _thick(self, pts, rgba, width: float, depth: bool = True, keep=None) -> None:
        pts = np.asarray(pts)
        if len(pts) < 2:
            return
        self.raster.lines(pts, rgba, width=width * getattr(self, "_frame_scale", 1.0), depth=depth, keep=keep)

    def _drop_cached(self, name: str) -> None:
        if self._raster is not None:
            self.raster.drop(name)

    # -- scene draws ---------------------------------------------------------------------------------------------
    def _boxes(self):
        if self.scene is None:
            return []
        out = []
        bodies = self.snapshot.bodies if self.snapshot is not None else None
        for i, b in enumerate(self.scene.rigid_boxes):
            if b.name in self.undrawn:
                continue
            xf = bodies[i] if bodies is not None and i < len(bodies) else np.array(b.start_pose())
            m = np.eye(4)
            m[:3, :3] = quat_to_matrix(xf[3:]) * np.array(b.half_extents)
            m[:3, 3] = xf[:3]
            off = self.ghost_offset(b.name)
            if off is not None:
                m[:3, 3] = m[:3, 3] + off
            if self.ghost_form is not None and self.ghost_form[0] == b.name:  # R or S: it follows the mouse
                m[:3, :3] = self.ghost_form[1] @ m[:3, :3] * self.ghost_form[2]
            out.append((b.name, m))
        return out

    def _draw_boxes(self):
        base = _rgb("solver.rigid") if self._film is None else _gamma(self.render_look().material("plastic").base_color)  # as it is rendered
        if self._edges_only and self._film is None:  # Wire and X-ray: colliders as their outlines
            alpha = 1.0 if self.shading == "wire" else VM.XRAY_EDGE_ALPHA * 2
            for name, m in self._boxes():
                rgb = self.mode_colour("rigid", name) or VM.wire_colour()
                self._lines(CUBE_EDGES @ m[:3, :3].T + m[:3, 3], (*rgb, alpha))
            return
        v, n = self._cube
        for name, m in self._boxes():
            self._mesh(v, n, base=self._colour(self.object_rgb(name, base), "rigid", name), model=m, keep=("cube", (v, n)), **self._film_look(name),
                       thermal=("rigid:" + name, np.asarray(v) @ m[:3, :3].T + m[:3, 3]) if self.shading == "heatmap" else None)

    def _piece_meshes(self, b, mine, serial):
        """A breakable's pieces (``mine``: body -> (fracture, piece)) as one vertex list, each piece's outside then
        inside faces, made once for each ``serial`` (its fracture and how often pieces broke again)."""
        from ...destruction.build import inside_of
        from ...fields.inside import pattern_value

        cache = self.__dict__.setdefault("_pieces", {})
        key = (b.name, serial, b.inside)
        hit = cache.get(b.name)
        if hit is not None and hit[0] == key:
            return hit[1]
        spec = inside_of(b)
        verts, norms, values, ranges, start = [], [], [], [], 0
        for _, p in mine.values():
            counts = []
            for inside in (False, True):
                f = p.faces[p.interior == inside]
                tri = p.vertices[f].reshape(-1, 3)
                n = np.cross(tri[1::3] - tri[0::3], tri[2::3] - tri[0::3])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
                verts.append(tri)
                norms.append(np.repeat(n, 3, axis=0))
                if spec is not None:
                    values.append(pattern_value(spec, tri + p.centre) if inside else np.zeros(len(tri)))
                counts.append(len(tri))
            ranges.append((start, counts[0], counts[1]))
            start += sum(counts)
        entry = (np.concatenate(verts).astype(np.float32), np.concatenate(norms).astype(np.float32),
                 np.concatenate(values).astype(np.float32) if values else None, ranges)
        cache[b.name] = (key, entry)
        return entry

    def _draw_pieces(self):
        if self.scene is None or not getattr(self.scene, "breakables", None):
            return
        from ...destruction import cuts

        bodies = self.snapshot.bodies if self.snapshot is not None else None
        again = getattr(self.snapshot, "cuts", None)
        scene = self.scene
        made_from = (sum(b.solver == "rigid" for b in scene.rigid_boxes), *[tuple(vars(b).values()) for b in scene.breakables])
        tree = self.slow.get("pieces", made_from, lambda: cuts.tree_of(scene), now=self._picture)
        if tree is None or len(tree.solids) != sum(b.solver == "rigid" for b in scene.breakables):  # (still the one before)
            return
        now = [] if again is None else cuts.from_array(again)
        outside, inside = _rgb("solver.rigid"), _rgb("text.dim")
        for i, ((_, whole, *_), mine) in enumerate(zip(tree.solids, tree.alive(now), strict=True)):
            b = [x for x in self.scene.breakables if x.solver == "rigid"][i]
            serial = (id(whole), tuple(c for c in now if c.breakable == i))
            verts, norms, values, ranges = self._piece_meshes(b, mine, serial)
            if b.name not in self.undrawn:
                ringed = values is not None and not self._veil_flat
                cut = WOOD_CUT if ringed and '"rings"' in b.inside else inside
                keep = ("pieces:" + b.name, (verts,))
                for (k, (_, p)), (start, n_out, n_in) in zip(mine.items(), ranges, strict=True):
                    xf = bodies[k] if bodies is not None and k < len(bodies) else np.array([*p.centre, 0, 0, 0, 1.0])
                    m = np.eye(4)
                    m[:3, :3] = quat_to_matrix(xf[3:])
                    m[:3, 3] = xf[:3]
                    self._mesh(verts, norms, base=self._colour(outside, "rigid", b.name), model=m, first=start,
                               count=n_out, keep=keep)
                    if n_in:
                        self._mesh(verts, norms, base=self._colour(cut, "rigid", b.name), model=m,
                                   first=start + n_out, count=n_in,
                                   inside=values if ringed else None,
                                   keep=("pieces-in:" + b.name, (verts,)) if ringed else keep)

    def _draw_rebar(self):
        c = getattr(self.snapshot, "bars", None) if self.snapshot is not None else None
        if not c or not len(c["n"]):
            return
        from ...destruction.rebar import tube

        vs, fs, base, at = [], [], 0, 0
        for n, r in zip(c["n"], c["r"], strict=True):
            if n > 1:
                v, f = tube(c["x"][at:at + n], float(r), 6)
                vs.append(v)
                fs.append(f + base)
                base += len(v)
            at += n
        if vs:
            v, f = np.ascontiguousarray(np.concatenate(vs), np.float32), np.concatenate(fs)
            self._mesh(v, CV.vertex_normals(v, f), f, base=(0.33, 0.2, 0.14))

    def _draw_joints(self):
        pts = getattr(self.snapshot, "joints", None) if self.snapshot is not None else None
        if pts is None or not len(pts):
            return
        r = 0.012
        segs = np.concatenate([np.stack([pts - r * e, pts + r * e], axis=1) for e in np.eye(3)]).reshape(-1, 3)
        self._lines(segs, (*_rgb("accent"), 1.0), depth=False)

    def _draw_sheets(self):
        sheets = getattr(self.snapshot, "sheets", None) if self.snapshot is not None else None
        if not sheets:
            return
        for name, (pts, tris) in sheets.items():
            if name in self.undrawn:
                continue
            base = self.object_rgb(name, SHEET_METAL)
            if name == self.selected:
                base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
            steel = self._film_look(name) or self._film_material("sheet_steel")
            self._mesh(pts, CV.vertex_normals(np.ascontiguousarray(pts, np.float32), tris), tris,
                       base=self._colour(base, "metal", name, selected=name == self.selected), **steel)

    def own_ground(self) -> bool:
        """What is shown is ground itself, land or an open sea: the floor and its grid at height zero would cover all that lies lower."""
        return self.shows_sea() or self.shows_land()

    def shows_sea(self) -> bool:
        """An open sea is drawn: the floor at z = 0 would cut through its waves, so it is left out."""
        from ...solvers.liquid import SEA, body_of

        return any(n.endswith(SEA) and body_of(n) not in self.undrawn for n in (getattr(self.snapshot, "seas", None) or {}))

    def _draw_seas(self):
        """The open sea round an ocean's simulated piece, in the water's look."""
        from ...solvers.liquid import CAPS, FOAM_COLOUR, body_of

        for name, (pts, tris) in (getattr(self.snapshot, "seas", None) or {}).items():
            if body_of(name) not in self.undrawn:
                rgb, rough = (FOAM_COLOUR, 0.9) if name.endswith(CAPS) else (WATER_LOOK[0], WATER_LOOK[2])
                self._mesh(pts, CV.vertex_normals(np.ascontiguousarray(pts, np.float32), tris), tris,
                           base=self._colour(_gamma(rgb), "water", name), rough=rough, metallic=0.0)

    def _draw_characters(self):
        away = self.undrawn
        chars = {n: c for n, c in self.characters().items() if n not in away}
        if self.flesh_layers:  # the Flesh verb: under the skin
            self._draw_flesh()
            chars = {n: c for n, c in chars.items() if self.flesh_layers.get(n, {}).get("skin", True)}
        for name, c in chars.items():
            m = c.get("mesh")
            if not m or not len(m["triangles"]):
                continue
            pts, tris = m["points"], m["triangles"]
            nrm = self._vertex_normals("char:" + name, pts, tris)
            base = _rgb("char.clay")
            if name == self.selected:
                base = tuple(0.75 * b + 0.25 * a for b, a in zip(base, _rgb("active"), strict=True))
            own = {}
            look = c.get("look")
            if look is not None and self._own_colours("character", name):  # its file's colours, solid parts only
                tris = look.live(tris)
                rgb = self.slow.get("skin:" + name, look.made_from(), lambda look=look: look.rgb, now=self._picture) if hasattr(look, "made_from") else look.rgb
                if why := self.slow.failed.get("skin:" + name):  # drawn plain, and the skin page says why
                    c["look_error"] = why
                if rgb is not None and len(rgb) == len(pts):  # a skin's colours take seconds the first time: plain until then
                    own = {"rgb": rgb, "tint": (*_rgb("active"), 0.25 if name == self.selected and c.get("source") != "pose" else 0.0)}  # posed: as it is
            hide = c.get("hide")
            if hide is not None and hide.marbled and self._own_colours("character", name):
                own = {"rgb": hide.skin_rgb(own.get("rgb"), getattr(look, "skin_points", None) if own else None), "tint": (*_rgb("active"), 0.25 if name == self.selected and c.get("source") != "pose" else 0.0)}
            if m.get("rgb") is not None:  # skin weights being painted
                own = {"rgb": m["rgb"]}
            self._mesh(pts, nrm, tris, keep=("char:" + name, (pts, tris, own.get("rgb"))),
                       thermal=("character:" + name, pts), **own, **self._film_material("clay"), base=self._colour(base, "character", name, selected=name == self.selected))
            if hide is not None and hide.stones is not None:
                pts, tris, rgb = hide.tops(pts, c.get("hidden"))
                if len(tris):
                    own = {"rgb": rgb, "tint": (*_rgb("active"), 0.25 if name == self.selected else 0.0)} if self._own_colours("character", name) else {}
                    self._mesh(pts, self._vertex_normals("stones:" + name, pts, tris), tris, thermal=("character:" + name, pts), **own,
                               **self._film_material("clay"), base=self._colour(base, "character", name, selected=name == self.selected))

    def _draw_flesh(self) -> None:
        """What lies under the skin of the characters the Flesh panel looks into, and the part being edited lit up."""
        for name, layers in self.flesh_layers.items():
            lit = layers.get("part", (None, None, None))
            only = self._alone is not None and lit[0] == "muscles"  # the line of what is selected goes round the picked muscle
            for k in ("bones", "breasts", "fat", "tested", "muscles"):
                if name in self.undrawn or k not in layers or (only and k != "muscles"):
                    continue
                pts, tris = layers[k]
                nrm, base = self._vertex_normals(f"flesh:{k}:{name}", pts, tris), _rgb("char.clay" if k == "tested" else f"flesh.{k}")
                see = {}
                if k == lit[0]:
                    tris = lit[2]
                    if k == "muscles":  # a deep one is seen through those over it
                        see = {"veil": 0.75, "state": State(blend=True, depth_write=False, cull="back", normals=False)}
                if len(tris) and not only:
                    self._mesh(pts, nrm, tris, base=base, **see, **self._film_material("clay"))
                if k == lit[0]:
                    self._mesh(pts, nrm, lit[1], base=tuple(0.35 * b + 0.65 * a for b, a in zip(base, _rgb("active"), strict=True)),
                               **self._film_material("clay"))

    def _draw_ghosts(self) -> None:
        ghosts = getattr(self, "live_ghosts", None)
        if not ghosts:
            return
        st = State(depth_write=False, cull="back", normals=False, blend=True)
        for i, (token, m) in enumerate(ghosts):
            nrm = self._vertex_normals(("ghost", i), m["points"], m["triangles"])
            self.raster.mesh(m["points"], nrm, m["triangles"], base=_rgb(token), veil=GHOST_VEIL, state=st)

    def _draw_cloth(self):
        from ...cloth.materials import SHEETS
        from ...look import LIBRARY  # noqa: F401 - Lit's fabric sheen reads it (film pass)

        away = self.undrawn
        cloth = {n: c for n, c in self.cloth().items() if n not in away and c.get("of", n) not in away}
        if not cloth:
            return
        st = self._mesh_state
        if not st.blend and not st.wire and self._film is None:  # garments lie on the skin: pulled towards the eye
            st = State(bias=-4.0, cull=st.cull, depth_test=st.depth_test, depth_write=st.depth_write)
        for name, c in cloth.items():
            pts = np.ascontiguousarray(c["points"], np.float32)
            nrm = c["normals"] if c.get("normals") is not None else self._vertex_normals("cloth:" + name, c["points"], c["triangles"])
            for panel, fabric, ids in c["panels"]:
                tris = np.ascontiguousarray(c["triangles"][ids], np.uint32)
                if not tris.size:
                    continue
                base = self.object_rgb(name, (c.get("colours") or {}).get(panel) or self.fabric_rgb(fabric))
                if self.cloth_highlight == (name, panel) or (name == self.selected and not panel):
                    base = tuple(0.72 * b + 0.28 * a for b, a in zip(base, _rgb("active"), strict=True))
                    rgb = self._colour(base, "cloth", name, selected=True)
                else:
                    rgb = self._colour(base, "cloth", name)
                film = self._film_look(name) or self._film_material(getattr(SHEETS.get(fabric), "look", "") or fabric, "cotton")
                if film and not self._film_look(name) and panel in (c.get("rough") or {}):  # an armor's metal says how smooth it is
                    film = {**film, "rough": c["rough"][panel]}
                self._mesh(pts, nrm, tris, base=rgb, state=st, thermal=("cloth:" + name, pts), **film)
            for fpts, ftris, frgb in c.get("fasteners", ()):
                if not len(ftris):
                    continue
                fpts = np.ascontiguousarray(fpts, np.float32)
                if self._film is not None:  # the film reads linear colours as they are
                    self._mesh(fpts, CV.vertex_normals(fpts, ftris), ftris, base=frgb, linear=True)
                    continue
                base = tuple(min(1.0, x ** (1 / 2.2)) for x in frgb)
                self._mesh(fpts, CV.vertex_normals(fpts, ftris), ftris, base=self._colour(base, "cloth", name),
                           state=st)

    def _draw_shader_check(self):
        if not self.shader_check:
            return
        from ...look import LIBRARY

        v, n = self._sphere
        for name, c, r in self.shader_spheres():
            m = LIBRARY.get(name)
            if m is None:
                continue
            model = np.eye(4)
            model[:3, :3] *= r
            model[:3, 3] = c
            if self._film is not None:
                self._mesh(v, n, base=m.base_color, model=model, keep=("sphere", (v, n)), rough=m.roughness,
                           metallic=m.metallic, linear=True)
                continue
            self._mesh(v, n, base=tuple(float(x) ** (1 / 2.2) for x in m.base_color), model=model,
                       keep=("sphere", (v, n)))

    def _field_pixel(self) -> float:
        h = self._view_px[1] if hasattr(self, "_view_px") else max(1.0, self.view_height() * self.devicePixelRatioF())
        return 2.0 * np.tan(0.5 * self.camera.fov) / max(1.0, h)

    def _draw_field(self) -> bool:
        live = self.traced_field()
        lives = [lv for lv in (live, *self.overlay_object_fields) if lv is not None]
        if len(lives) > 1 and self.raster.note is None:  # (a note is of all there is, seen or not)
            out = self.raster.unseen(np.array([lv.lo for lv in lives]), np.array([lv.hi for lv in lives]))
            off = [lv for lv, o in zip(lives, out, strict=True) if o and not lv.pieces]
            if off:
                self.raster.hold(off)
                lives = [lv for lv, o in zip(lives, out, strict=True) if lv.pieces or not o]
        for lv in lives:
            self._trace(lv, self.object_rgb(lv.node, _rgb("geo.display")), "geo")
        return live is not None

    _places: Any = None  # where the store being traced stands, for the parts of an assembly

    def _trace(self, live, display, kind: str, look=None) -> None:
        """Trace one brick store (field_store.LiveField) in the current view mode, or through the film program."""
        from ..field_store import grid_step

        if live.pieces:
            self._trace_parts(live, display, kind)
            return
        R, pixel, mode = self.raster, self._field_pixel(), self.shading
        step = grid_step(live)
        if self._film is not None:
            prog, st = self._film[0], self._film[1]
            if prog == "depth":
                ext = float(np.max(np.asarray(live.hi) - np.asarray(live.lo)))
                texel = self._shadow_pixel or 2.0 * ext / max(1, self._film_pass.shadow_n if self._film_pass is not None else 1)
                R.field(live, places=self._places, base=display, pixel=texel, mode=4,
                        grid_step=step, state=st, ortho_dir=self._shadow_dir)
            else:
                R.field(live, places=self._places, base=display, pixel=pixel, mode=3, grid_step=step, state=State(normals=False), look=look,
                        own=(m["rough"], m["metallic"]) if (m := self._film_look(live.node) if kind == "geo" else {}) else None)
            return
        if mode == "xray":
            if self._edges_only:
                return  # one pass draws every layer and its lines
            R.field(live, places=self._places, base=self.mode_colour(kind) or display, pixel=pixel, mode=2, line=VM.wire_colour(),
                    alpha=VM.XRAY_ALPHA, edge_alpha=min(1.0, 2.0 * VM.XRAY_EDGE_ALPHA), grid_step=step,
                    state=State(blend=True, depth_test=False, depth_write=False))
        elif mode == "wire":
            R.field(live, places=self._places, base=display, pixel=pixel, mode=1, line=self.mode_colour(kind) or VM.wire_colour(),
                    edge_alpha=0.3, grid_step=step)
        else:
            plain = self.mode_colour(kind)  # a view that says something with the colour hides the paint
            R.field(live, places=self._places, base=plain or display, pixel=pixel, grid_step=step, paint=plain is None)

    def _trace_parts(self, live, display, kind: str) -> None:
        """An assembly's solids, each at its places, in its material's colour: one draw for all the bolts of a kind."""
        from ..field_store import shown_parts

        for part, rgb, at in shown_parts(live, self.parts_look, None if self._alone is None else display):  # (the outline's mask is one white)
            self._places = at
            try:
                self._trace(part, rgb, kind)
            finally:
                self._places = None
        if self.parts_core is not None and self.parts_core.node == live.node and self._alone is None and self.shading not in ("wire", "xray"):
            from ..field_store import CORE_RGB

            self._trace(self.parts_core, CORE_RGB, kind)

    def mpm_lives(self) -> list:
        """[(LiveField, colour)] of each shown MPM body's surface (sand, snow, mud as bricks), packed with the frame (app/ready.py)."""
        from ...solvers.liquid import body_of
        from ..ready import lives

        snap = self.snapshot
        surf = dict(getattr(snap, "mpm_surfaces", None) or {}) if snap is not None else {}
        water = (getattr(snap, "liquid_surfaces", None) or {}) if snap is not None else {}
        surf.update(water)  # water traced the same way, in its own look (_mpm_look)
        if not surf:
            return []
        packed, out = lives(snap), []
        for name in surf:
            if name in self.undrawn or (name in water and body_of(name) in self.undrawn) or owner(name) in self.undrawn or name not in packed:
                continue
            out.append((packed[name], self._mpm_look(name)))
        return out

    def _mpm_look(self, name: str) -> tuple:
        """(colour, second colour, roughness) of an MPM body's material (linear RGB)."""
        if name in (getattr(self.snapshot, "liquid_surfaces", None) or {}):
            if self._film is not None and owner(name) != name:  # a puddle: millimetres of clear water, so what
                return self._puddle_look()  # shows is the soaked ground through it, and the sky in it
            from ...solvers.liquid import FOAM, FOAM_COLOUR

            return (FOAM_COLOUR, FOAM_COLOUR, 0.9) if name.endswith(FOAM) else WATER_LOOK
        rec = getattr(self.snapshot, "mpm", {}).get(name)
        if rec is None or len(rec) < 5:
            return (0.7, 0.6, 0.45), (0.5, 0.4, 0.3), 0.5
        return tuple(float(c) for c in rec[2]), tuple(float(c) for c in rec[3]), float(rec[4])

    def _puddle_look(self) -> tuple:
        from ...weather.ground import wet_albedo

        w = self.weather_view.now()
        film = self._film_pass
        if film is not None and w is not None and w.get("flat"):
            dry = (film.look.floor or film.look.material("concrete")).base_color
        else:
            dry = tuple(c**2.2 for c in _rgb("geo.display"))
        c = tuple(float(v) for v in wet_albedo(dry, 1.0, 1.0))
        return c, c, 0.04

    def _mpm_extra(self, name: str) -> dict:
        """The rest of an MPM body's Lit look (materials.Material: mottle, and snow's F0, micro relief, glints,
        wrap); defaults where the snapshot has none."""
        rec = getattr(self.snapshot, "mpm", {}).get(name)
        extra = rec[5] if rec is not None and len(rec) > 5 and isinstance(rec[5], dict) else {}
        return {"mottle": (MOTTLE_SCALE, MOTTLE_AMOUNT), "f0": 0.0, "micro": (0.0, 0.0), "glints": 0.0,
                "wrap": (0.0, 0.0, 0.0), **extra}

    def _draw_mpm_surfaces(self) -> None:
        """Sand, snow and mud as their surfaces' bricks, each body in its material's colour; Lit adds the
        material's roughness and mottles it towards its second colour. Then sand's render grains over them."""
        dotted = getattr(self.snapshot, "liquid_surfaces", None) if len(self._water_dots()[0]) else None
        for live, (rgb, rgb2, rough) in self.mpm_lives():  # (the shaders take display colours: gamma 2.2)
            if dotted and live.node in dotted:
                continue
            c1, c2 = _gamma(rgb), _gamma(rgb2)
            ex = self._mpm_extra(live.node)
            look = (rough, *ex["mottle"][:2], c2, (ex["f0"], ex["micro"][0], ex["glints"], ex["micro"][1]), ex["wrap"])
            self._trace(live, c1, "mpm", look=look if self._film is not None else None)
        if self._film is None:
            return
        prog = self._film[0]
        for pos, radius, rgb, shade, rgb2, rough, f0 in self.sand_grains():
            if prog == "depth":
                self.raster.spheres(pos, None, radius, (0, 0, 0), (0, 0, 0), (0, 0, 1), prog="sphere_shadow",
                                    state=State(bias=2.0))
            else:  # the roughness in the rng slot: sphere_lit_fs reads extra.z (and extra.w: an ice grain's F0,
                # 1 for an opaque one); the shade picks each grain's colour
                self.raster.spheres(pos, shade, radius, _gamma(rgb), _gamma(rgb2), (0, 0, 1), rng=(rough, f0 or 1.0),
                                    prog="sphere_lit", state=State(normals=False))

    def sand_grains(self) -> list:
        """[(points, radius, colour, shades, second colour, roughness)] of each shown body's render grains (sand)."""
        snap = self.snapshot
        grains = getattr(snap, "mpm_grains", None) if snap is not None else None
        if not grains:
            return []
        out = []
        for name, (pos, shade, radius) in grains.items():
            if name in self.undrawn or not len(pos):
                continue
            rgb, rgb2, rough = self._mpm_look(name)
            out.append((np.asarray(pos, np.float32), float(radius), rgb, np.asarray(shade, np.float32), rgb2, rough,
                        float(self._mpm_extra(name)["f0"])))
        return out

    def _draw_template_fields(self) -> None:
        from ..field_store import grid_step

        lives = [t for t in getattr(self, "overlay_template_fields", ()) if t is not None]
        for live in lives:
            self.raster.field(live, base=_rgb("geo.template"), pixel=self._field_pixel(), mode=1,
                               line=_rgb("geo.template"), edge_alpha=0.3, grid_step=grid_step(live),
                               state=State(depth_test=False, depth_write=False))

    def _draw_overlay_faces(self):
        traced = self._draw_field()
        self.stream_overlay()
        for i, m in enumerate((None if traced else self.overlay_display, *self.overlay_effects)):
            self._overlay_mesh_faces(m, f"_{i}" if i else "")

    def _overlay_copies(self, m, tag: str) -> None:
        """A forest: its copies, as fine as this camera sees them."""
        if m is None or m.copies is None:
            self._drop_cached("overlay_copies" + tag)
            self._drop_cached("overlay_copies" + tag + "_picked")
            return
        w, h = getattr(self, "_view_px", None) or self.view_rect()[2:]
        eye, view, proj = self._camera(w, h)[:3]
        lit = self._film is not None
        basis = (-view[2, :3], view[0, :3], view[1, :3])
        if O.refresh_copies(m, eye, basis, self.camera.fov if self.camera.ortho else 2.0 * np.arctan(1.0 / abs(proj[1, 1])), w / h, h, outside=0.1 if lit else 0.0,
                            wait=self._picture):
            self.update()  # (a better choice for this camera is on its way)
        display = _rgb("geo.display")
        c = self._colour(display, "geo", m.label)
        kw: dict[str, Any] = {"base": c, "own": tuple(c) == tuple(display), "name": "overlay_copies" + tag}
        if lit:
            prog, st, rough, metal = self._film
            self.raster.copies(m.copies, m.picked, state=st, prog=prog, extra=(float(rough), float(metal), 0.0, 0.0), **kw)
            return
        st = self._mesh_state
        self.raster.copies(m.copies, m.picked, state=st, veil=self._veil, flat=self._veil_flat, **kw)

    def _overlay_mesh_faces(self, m, tag: str) -> None:
        self._overlay_copies(m, tag)
        if m is None or not len(m.tris):
            if not tag:
                self._drop_cached("overlay_faces")
            return
        pts, nrm, tris = O.shaded(m)
        display = self.object_rgb(m.label, _rgb("geo.display"))
        st = self._mesh_state
        if not st.blend and not st.wire and self._film is None and not m.fine:
            st = State(bias=1.0)  # edges drawn later sit on top of the faces
        elif m.copies is not None and st == State() and self._film is None and self.overlay_field is not None:
            st = State(bias=-1.0)  # a field is drawn up to a pixel nearer than it is: a village's earth lies just over the land
        count = int(np.asarray(m.tris).size)
        runs = m.material_runs if sum(r[1] for r in m.material_runs) * 3 == count else []
        inside = m.inside if m.inside is not None and len(m.inside) == len(m.points) else None
        keep = ("overlay_faces" + tag, (pts, tris, nrm))
        if inside is not None and not self._veil_flat:
            keep = ("overlay_faces_in" + tag, (m.points, m.tris, nrm, inside))
        else:
            inside = None
        for first, n, rgb in runs or [(0, count // 3, None)]:
            self._mesh(pts, nrm, tris, base=self._colour(rgb or display, "geo", m.label), state=st, first=3 * first,
                       count=3 * n, inside=inside, keep=keep, fine=m.fine)

    def _draw_light_sheets(self, hits=None) -> None:
        """Windows: flat faces in their own light, over what is behind them. ``hits``: where each pixel's camera ray
        landed (Rendered's moving frames), instead of the view's depth."""
        sheets = O.far_first((self.overlay_display, *self.overlay_effects), self.camera.eye())
        if not sheets:
            self._sheet_fine = None
            return
        import slangpy as spy

        R, (col, nrm, dep) = self.raster, self.targets
        x0, y0, w, h = view = R._viewport
        ss = 4 if w * h < 1_200_000 else 3 if w * h < 2_600_000 else 2
        fine = self._sheet_fine
        if fine is None or (fine.width, fine.height) != (w * ss, h * ss):
            use = spy.TextureUsage.render_target | spy.TextureUsage.shader_resource
            fine = self._sheet_fine = self.device.create_texture(format=spy.Format.rgba16_float, width=w * ss, height=h * ss, usage=use)
        block = {"origin": spy.int2(int(x0), int(y0)), "ss": ss, "pad": 0}
        enc = R.enc
        hides_by = ("sheet", {"SheetIn": {**block, "depth": dep}}) if hits is None else ("sheet_traced", {"TracedIn": {"hit": hits, "width": w, "ss": ss}})
        R.end()
        R.begin_targets(enc, [fine], None)
        up = np.array([0.0, 0.0, 1.0], np.float32)
        for i, (pts, tris, rgb, hides) in enumerate(sheets):
            R.mesh(pts, np.broadcast_to(up, pts.shape), tris, rgb=rgb, flat=True, veil=1.0 - hides, prog=hides_by[0], keep=(f"sheet_{i}", (pts,)),
                   state=State(blend=True, depth_test=False, depth_write=False), blocks=hides_by[1])
        R.end()
        R.begin(enc, col, nrm, dep, load=True)
        R._viewport = view
        R.fullscreen("sheets_over", State(blend="over", depth_test=False, depth_write=False, normals=False), {"SheetsIn": {**block, "fine": fine}})

    def _draw_overlay_lines(self, sheets: bool = True):
        self.stream_overlay()
        if sheets:
            self._draw_light_sheets()
        cross = max(self.camera.distance * 0.012, 1e-4)
        self._draw_template_fields()
        r, g, b = _rgb("geo.template")
        for t in self.overlay_templates:
            for pts in (t.edges, t.boxes, O.crosses(t.crosses, cross)):
                self._thick(pts, (r, g, b, 0.45), 1.0, depth=False)
            self._thick(t.lines, (r, g, b, 0.45), 1.0, depth=False)
        for seg, rgb in self.hair_lines():
            eye = self.camera.eye()
            light = np.asarray(eye, float) + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
            for pts, col in O.shade_fibres(seg, rgb, eye, light):
                self._thick(pts, (*col, 1.0), 1.0)
        for e in self.overlay_effects:  # what is wired into an Effect Output
            self._overlay_lines_of(e, cross)
            if len(e.crosses) and len(e.cross_rgb) == len(e.crosses):
                for pts, col in O.colour_groups(e.crosses, e.cross_rgb):
                    self._thick(O.crosses(pts, cross), (*col, 1.0), 1.5)
            else:
                self._thick(O.crosses(e.crosses, cross), (*_rgb("geo.points"), 1.0), 1.5)
            self._thick(O.shown_edges(e, self.shading), (*_rgb("geo.wire"), 0.9), 1.0)
            self._thick(e.boxes, (*_rgb("geo.points"), 1.0), 1.5)
            if len(e.fibres):
                eye = self.camera.eye()
                light = np.asarray(eye, float) + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
                for pts, col in O.shade_fibres(e.fibres, e.fibre_rgb, eye, light):
                    self._thick(pts, (*col, 1.0), 1.0)
        for pts, (token, strength) in self.force_lines():
            self._thick(pts, (*_rgb(token), strength), 1.5)
        r, g, b = _rgb("select")  # what a field tool is drawing: a field is shown with no display mesh
        fp = getattr(self, "field_preview", None)
        for loop in (fp if isinstance(fp, list) else [fp] if fp is not None else []):  # one a copy of a live cutter
            loop = np.asarray(loop, np.float32)
            if len(loop) < 2:
                continue
            self._thick(np.stack([loop, np.roll(loop, -1, axis=0)], 1).reshape(-1, 3), (r, g, b, 1.0), 2.0,
                        depth=False)
        m = self.overlay_display
        if m is None or not len(m.edges) or self.traced_field() is not None:
            self._drop_cached("overlay_wires")
        if m is None:
            return
        if len(m.fibres):
            eye = self.camera.eye()
            light = np.asarray(eye, float) + np.array([0.6, -0.4, 1.0]) * max(self.camera.distance, 0.1)
            for pts, col in O.shade_fibres(m.fibres, m.fibre_rgb, eye, light):
                self._thick(pts, (*col, 1.0), 1.0)
        r, g, b = _rgb("geo.wire")
        if self.traced_field() is None:
            edges = O.shown_edges(m, self.shading)
            self._thick(edges, (r, g, b, 0.9), 1.0, keep=("overlay_wires", (edges,)))
        r, g, b = _rgb("select")
        self._thick(self.groom_preview(), (r, g, b, 1.0), 2.5, depth=False)
        self._thick(self.cloth_preview(), (r, g, b, 1.0), 2.0, depth=False)
        r, g, b = _rgb("vp.cursor")
        self._thick(self.groom_cursor(), (r, g, b, 0.9), 1.0, depth=False)
        r, g, b = _rgb("geo.points")
        if len(m.crosses) and len(m.cross_rgb) == len(m.crosses):
            for pts, col in O.colour_groups(m.crosses, m.cross_rgb):
                self._thick(O.crosses(pts, cross), (*col, 1.0), 1.5)
        else:
            self._thick(O.crosses(m.crosses, cross), (r, g, b, 1.0), 1.5)
        self._thick(m.boxes, (r, g, b, 0.95), 1.5)
        self._overlay_lines_of(m, cross)

    def _overlay_lines_of(self, m, cross: float) -> None:
        """A mesh's lines that have colours of their own."""
        if len(m.lines):
            for pts, col in O.colour_groups(m.lines.reshape(-1, 6), m.line_rgb):
                self._thick(pts.reshape(-1, 3), (*col, 1.0), 1.5)

    def _draw_arrange_points(self):
        if not self.arrange_points:
            return
        r, g, b = _rgb("solver.cloth")
        if len(self.arrange_body):  # the body at rest, which the points belong to
            self._thick(self.arrange_body.reshape(-1, 3), (r, g, b, 0.35), 1.0)
        size = max(self.camera.distance * 0.008, 4e-3)
        pos = np.array([pt["position"] for pt in self.arrange_points], float)
        nrm = np.array([pt["normal"] for pt in self.arrange_points], float)
        stalks = np.stack([pos, pos + nrm * size * 4], 1).reshape(-1, 3)
        for depth, alpha in ((False, 0.3), (True, 1.0)):
            self._thick(O.crosses(pos, size), (r, g, b, alpha), 2.5, depth=depth)
            self._thick(stalks, (r, g, b, alpha), 1.5, depth=depth)

    def _draw_seam_lines(self):
        for c in self.cloth().values():
            for line, rgb, _dia in c.get("stitches", ()):
                if len(line) > 1:
                    col = tuple(min(1.0, x ** (1 / 2.2)) for x in rgb)
                    self._thick(np.stack([line[:-1], line[1:]], 1).reshape(-1, 3), (*col, 1.0), 2.0)
            for sm in c.get("seams", ()):
                q = QColor(ClothV.SEAM_COLOURS[sm["index"] % len(ClothV.SEAM_COLOURS)])
                r, g, b = q.redF(), q.greenF(), q.blueF()
                edges = np.concatenate([np.stack([e[:-1], e[1:]], 1).reshape(-1, 3) for e in (sm["a"], sm["b"])])
                rr, rg, rb = _rgb("state.error") if sm["twisted"] else (r, g, b)
                rungs = sm["rungs"].reshape(-1, 3)
                for depth, alpha in ((False, 0.25), (True, 1.0)):
                    self._thick(edges, (r, g, b, alpha), 3.0, depth=depth)
                    self._thick(rungs, (rr, rg, rb, alpha * 0.85), 1.5, depth=depth)

    @contextmanager
    def _in_the_clear(self):
        """What is drawn meanwhile stays off the bars, the sidebar and the view's header, whose words lie bare on the shot."""
        x0, y0, w, h = self.raster._viewport
        vx, vy, vw, vh = self.view_rect()
        r = self.clear_rect()
        if self.under_header is not None:
            r.setTop(min(r.bottom(), max(r.top(), self.under_header())))
        k = w / max(vw, 1)
        left, top = int(max(x0, round(x0 + (r.left() - vx) * k))), int(max(y0, round(y0 + (r.top() - vy) * k)))
        right, low = int(min(x0 + w, round(x0 + (r.right() - vx) * k))), int(min(y0 + h, round(y0 + (r.bottom() - vy) * k)))
        self.raster.clip = (left, top, max(left, right), max(top, low))
        try:
            yield
        finally:
            self.raster.clip = None

    def _draw_handles(self):
        if self.plain:
            return
        self.follow_handles()
        with self._in_the_clear():
            self._draw_gizmos()

    def _draw_gizmos(self):
        k, sets = self._frame_scale, []
        for g in self.handles:
            if g.node in self.unseen:
                continue
            for sh in g.shapes(self.camera, self.view_height()):
                rgba = (*_rgb(sh.token), sh.alpha)
                sets += [(sh.lines, rgba, sh.width * k), (np.repeat(sh.dots, 2, axis=0), rgba, sh.dot * k)]
        self.raster.line_sets(sets)

    def _draw_tank(self):
        if self.scene is None or self.scene.tank is None:
            return
        lo, hi = np.array(self.scene.tank.lo), np.array(self.scene.tank.hi)
        c, s = (lo + hi) / 2, (hi - lo) / 2
        r, g, b = _rgb("vp.tank")
        self._lines(CUBE_EDGES * s + c, (r, g, b, 0.22), depth=False)
        self._lines(CUBE_EDGES * s + c, (r, g, b, 0.7))

    def _outline_selected(self) -> None:
        """A line round what is selected, whatever it is made of: that is drawn alone into a mask of its own, and the
        mask's edge goes over the shot (judges, 2026-12-24: boxes had brackets, other shapes had nothing)."""
        names = self.outlined
        if not names or self.plain:
            return
        R, (col, nrm, dep) = self.raster, self.targets
        size = (col.width, col.height)
        if self._mask is None or (self._mask[0].width, self._mask[0].height) != size:
            self._mask = make_targets(self.device, *size)
        enc, view = R.enc, R._viewport
        mode, film, state = self.shading, self._film, self._mesh_state
        R.end()
        R.begin(enc, *self._mask)
        R._viewport = view
        self.shading, self._film, self._mesh_state = "solid", None, State()
        bare: frozenset = frozenset()  # what draws nothing
        try:
            worn = {n: c["of"] for n, c in self.cloth().items() if c.get("of")}
            for alone in self.outlined_each:
                self._alone = alone | {n for n, of in worn.items() if of in alone}  # the line goes round clothes and armor too
                before = R.draws
                self._draw_boxes()
                self._draw_pieces()
                self._draw_sheets()
                self._draw_characters()
                self._draw_cloth()
                self._draw_mpm_surfaces()
                traced = self.traced_field()
                for lv in (traced, *self.overlay_object_fields):
                    if lv is not None and lv.node in self._alone:
                        self._trace(lv, (1.0, 1.0, 1.0), "geo")
                for i, m in enumerate((None if traced else self.overlay_display, *self.overlay_effects)):
                    if m is not None and m.label in self._alone and m.copies is not None:
                        one = self.picked_copy
                        c = m.copies
                        picked = c.alone(c.beside(one[1])) if one is not None and one[0] == m.label and one[1] < len(c.M) else m.picked
                        if picked is not None:
                            R.copies(c, picked, name="overlay_copies" + (f"_{i}" if i else ""), chosen=f"outlined_copies_{i}")
                        if one is not None and one[0] == m.label:
                            continue
                    if m is not None and m.label in self._alone and len(m.tris):
                        self._mesh(m.points, O.shading_normals(m), m.tris, base=(1.0, 1.0, 1.0), keep=(f"outlined_{i}", (m.points, m.tris)))
                if R.draws == before:
                    bare |= alone
        finally:
            self._alone, self.shading, self._film, self._mesh_state = None, mode, film, state
            R.end()
            R.begin(enc, col, nrm, dep, load=True)
            R._viewport = view
        self.unlined = bare
        if bare == names:
            return
        line, key = colour(str(TOKENS["sel.outline"])), sel_colour("sel.keyline")
        R.fullscreen("outline", State(blend=True, depth_test=False, depth_write=False, normals=False), {"OutlineIn": {
            "mask": self._mask[1], "line": (line.redF(), line.greenF(), line.blueF(), 1.0),
            "key": (key.redF(), key.greenF(), key.blueF(), 0.8 * key.alphaF()),
            "width": max(1.0, 2.0 * getattr(self, "_frame_scale", 1.0)), "pad": 0.0}})

    _mask: Any = None
    unlined: frozenset = frozenset()  # what is selected and had nothing to draw a line round: it keeps its brackets
    _alone: Any = None  # while the mask is drawn: the only names there are

    @property
    def undrawn(self) -> Any:
        away = super().undrawn
        return away if self._alone is None else _AllBut(self._alone, away)

    def _draw_selection(self):
        self._outline_selected()
        for name, m in self._boxes():
            if name != self.selected or name in self.outlined - self.unlined:
                continue
            pts = (CUBE_EDGES * 1.02) @ m[:3, :3].T + m[:3, 3]
            line = sel_colour("sel.line")
            r, g, b = line.redF(), line.greenF(), line.blueF()
            self._lines(pts, (r, g, b, 0.35), depth=False)
            self._lines(pts, (r, g, b, 1.0))
            key = sel_colour("sel.keyline")
            outer = (CUBE_EDGES * 1.035) @ m[:3, :3].T + m[:3, 3]
            if key.alphaF() > 0:
                self._lines(outer, (key.redF(), key.greenF(), key.blueF(), key.alphaF()))
            else:
                self._lines(outer, (r, g, b, 0.6))

    # -- Rendered ----------------------------------------------------------------------------------------------
    def set_look(self, look) -> None:
        """Light Lit and Rendered with ``look`` (a Look; None = follow the scene's lighting again)."""
        self._look = look
        if self._film_pass is not None:
            self._film_pass.look = self.render_look()
        self.update()

    def rendered_progress(self) -> tuple[int, int, tuple[int, int, str]] | None:
        """How far Rendered's first picture is (RenderedView.progress), None when none is being made."""
        r = self._rendered
        return r.progress() if r is not None and self.shading == "rendered" else None

    def cancel_rendered(self) -> bool:
        """Esc while Rendered prepares its scene: back to Solid (the window's buttons follow); the job is dropped."""
        r = self._rendered
        if self.shading != "rendered" or r is None or not r.preparing:
            return False
        set_shading = getattr(self.window(), "set_shading", None)
        if callable(set_shading):
            set_shading("solid")
        else:
            self.set_shading("solid")
        return True

    def rest_view(self, seconds: float) -> None:
        """Rendered draws no more of its still view for so long, unless something moves: what is coming needs the GPU."""
        for r in (got := self._renderers()):
            r.rest_until = time.monotonic() + seconds
        if got and seconds > 0:
            QTimer.singleShot(int(seconds * 1000) + 20, self, self.update)  # it goes on, whatever became of it

    def wants_frames(self) -> bool:
        now = time.monotonic()
        for v in self.view_list:
            r, shading = (self._rendered, self.shading) if v is self.view_now else (v._rendered, v.shading)
            if shading == "rendered" and r is not None and r.converging() and now >= r.rest_until:
                return True
        return False

    def _onto(self, enc, col, tex, x0: int, y0: int) -> None:
        """Put a view's traced picture in its place in the frame."""
        import slangpy as spy

        if (tex.width, tex.height) == (col.width, col.height):
            enc.blit(col, tex)
            return
        mid = getattr(self, "_pane_tex", None)
        if mid is None or (mid.width, mid.height, mid.format) != (tex.width, tex.height, col.format):
            U = spy.TextureUsage
            mid = self._pane_tex = self.device.create_texture(format=col.format, width=tex.width, height=tex.height,
                                                              usage=U.render_target | U.shader_resource | U.copy_source | U.copy_destination)
        enc.blit(mid, tex)  # (blit changes the format and covers a whole target; copy does neither)
        w, h = min(tex.width, col.width - x0), min(tex.height, col.height - y0)
        enc.copy_texture(col, 0, 0, spy.uint3(x0, y0, 0), mid, 0, 0, spy.uint3(0, 0, 0), spy.uint3(w, h, 1))

    def _paint_rendered(self, enc, x0: int, width: int, height: int) -> bool:
        """Rendered: the path-traced frame (rendered.py) under the wires and handles. False when the renderer
        has nothing to draw (no traced field): the view falls back to Solid's look for this frame."""
        from .rendered import RenderedView

        if self._rendered is None:
            self._rendered = RenderedView(self.device, self.textures, self.texture_budget,
                                          on_baked=self.update, results=self._bake_results,
                                          film_preview=self.film_preview)
        R = self.raster
        col, nrm, dep = self.targets
        R.end()
        tex = self._rendered.encode(enc, self, width, height, sync=self._picture and self.settle_pictures)
        if tex is None:
            R.begin(enc, col, nrm, dep, load=True)
            return False
        self._onto(enc, col, tex, x0, self.pane_y)
        R.begin(enc, col, nrm, dep, load=True)
        R.set_viewport(x0, width, self.pane_y, height)
        eye, view, proj, _, _ = self._camera(width, height)
        R.set_camera(view, proj, eye, LIGHT)
        self._vp, self._view_px = R.view_proj, (width, height)
        self._pictures_in_rendered(enc, x0, width, height)
        if self.show_outline:
            self._draw_selection()
        hits = self._rendered.moving_hits()
        if hits is not None:  # (the still picture has the windows, with their glow)
            self._draw_light_sheets(hits)
        self._draw_overlay_lines(sheets=False)
        self._draw_cameras()
        self._draw_handles()
        return True

    # -- Lit ---------------------------------------------------------------------------------------------------
    def _film_look(self, name: str) -> dict:
        """Roughness and metalness of an object's own look for the Lit pass ({}: it has none, or outside Lit)."""
        d = self.object_material(name) if self._film is not None and self._film_pass is not None else None
        return {} if d is None else {"rough": d["roughness"], "metallic": d["metallic"]}

    def _film_material(self, name, fallback=None) -> dict:
        """Roughness and metalness of a library material for the Lit pass ({} outside Lit)."""
        if self._film is None or self._film_pass is None:
            return {}
        from ...look import LIBRARY

        look = self._film_pass.look
        if fallback is not None and name not in LIBRARY and name not in look.materials:
            name = fallback
        m = look.material(name)
        return {"rough": m.roughness, "metallic": m.metallic}

    hurried: Any = staticmethod(lambda: False)  # whether a drag is redrawing the view: Lit then draws at its plain size, with a coarser shadow

    unshadowed: Any = staticmethod(lambda: False)  # whether the sun casts none for now: parts pulled apart to be looked at

    def lit_bounds(self):
        b = self.scene_bounds()
        rb = SC.bounds(self.shader_spheres()) if b is not None and self.shader_check else None
        if b is not None and rb is not None:
            b = (np.minimum(b[0], rb[0]), np.maximum(b[1], rb[1]))
        return b

    def grain_points(self) -> list:
        """[(points, radius, colour)] of each shown MPM body (sand, snow, mud) drawn as grains: those without a surface."""
        snap = self.snapshot
        if not self.show_particles or snap is None or not getattr(snap, "mpm", None):
            return []
        surf = {live.node for live, _ in self.mpm_lives()}  # a store that cannot be traced falls back to grains
        return [(np.asarray(rec[0], np.float32), snap.mpm_radius, tuple(float(c) for c in rec[2]))
                for name, rec in snap.mpm.items()
                if name not in self.undrawn and len(rec[0]) and name not in surf]

    def _film_draw(self, prog: str, state, look=None, shadow_dir=None, shadow_pixel: float | None = None) -> None:
        """The scene's surfaces through a film program: "depth" (a shadow map: ``shadow_dir`` for parallel
        rays, ``shadow_pixel`` how wide a texel of a lamp's is) or "lit" (HDR)."""
        plastic = look.material("plastic").roughness if look is not None else 0.5
        self._film = (prog, state, plastic, 0.0)
        self._shadow_dir, self._shadow_pixel = shadow_dir, shadow_pixel
        try:
            self._draw_boxes()
            self._draw_pieces()
            self._draw_sheets()
            self._draw_seas()
            self._film = (prog, state, look.material("clay").roughness if look is not None else 0.5, 0.0)
            self._draw_characters()
            self._draw_cloth()
            self._film = (prog, state, 0.5, 0.0)
            self._draw_overlay_faces()
            self._draw_mpm_surfaces()
            self._draw_shader_check()
        finally:
            self._film = None

    def _sky_light(self) -> tuple | None:
        """What the look's sky shines with (FilmPass.sky_light): while a new sky's is worked out the one before, None without one."""
        from .film import NO_SKY, sky_light_of

        of = sky_light_of(self.render_look().world)
        if of is None:
            return NO_SKY
        got = self.slow.get("sky", *of, now=self._picture)
        return NO_SKY if got is None and "sky" in self.slow.failed else got

    def _paint_lit(self, enc, x0: int, w: int, h: int) -> None:
        """Lit (film.py), then the thin overlays drawn over the film frame."""
        from .film import NO_SKY, FilmPass

        if self._film_pass is None:
            self._film_pass = FilmPass(self.raster)
        self._film_pass.look = self.render_look()
        self._film_pass.sky_light = self._sky_light() or NO_SKY
        self._film_pass.render(enc, self, x0, w, h)
        self._camera_fx(enc, x0, w, h)
        R = self.raster
        eye, view, proj, _, _ = self._camera(w, h)
        R.set_camera(view, proj, eye, LIGHT)
        self._vp, self._view_px = R.view_proj, (w, h)
        self._draw_pictures("back", "default")
        if not self.floor_seen():  # the floor has the grid on it; without it the see-through one shows where it was
            self._paint_grid()
        tank = self.scene.tank if self.scene is not None else None
        if tank is not None and self.show_tank:
            lo, hi = np.array(tank.lo, float), np.array(tank.hi, float)
            self._lines(CUBE_EDGES * ((hi - lo) / 2) + (lo + hi) / 2, (0.85, 0.9, 0.95, 0.28))
        if self.show_outline:
            self._draw_selection()
        self._draw_overlay_lines()
        self._draw_seam_lines()
        self._draw_arrange_points()
        self._draw_cameras()
        self._draw_handles()

    # -- points ------------------------------------------------------------------------------------------------
    def _sprite_style(self, kind: str, values: str | None = None):
        """(mode, deep override, range, alpha, radius factor) of a kind of points in the current view mode."""
        mode = self.shading
        alpha = VM.XRAY_ALPHA if mode == "xray" else 1.0
        if mode in ("wire", "color"):
            return 2, self.mode_colour(kind), (0.0, 1.0), alpha, \
                VM.WIRE_POINT if mode == "wire" else 1.0
        if mode == "heatmap":
            vals, rng = self.heat()
            if values in vals and rng is not None:
                return 1, None, rng, alpha, 1.0
            return 2, VM.nodata_colour(), (0.0, 1.0), alpha, 1.0
        return 0, None, (0.0, 1.0), alpha, 1.0

    def _sprites(self, pos, values, radius, deep, foam, kind, which, view, light):
        mode, flat, rng, alpha, k = self._sprite_style(kind, which)
        self.raster.spheres(pos, values, radius * k, flat or deep, foam, view[:3, :3] @ np.asarray(light),
                             mode=mode, rng=rng, alpha=alpha)

    def _water_dots(self) -> tuple:
        """(places, radius, values) of the dots that stand for the water where numbers say more than its surface, which is not drawn
        then: how fast it goes (Heatmap's speed), and a hot liquid's particles (Heatmap's temperature, and Debug)."""
        snap = self.snapshot
        none = np.zeros((0, 3), np.float32), 0.0, np.zeros(0, np.float32)
        if snap is None or self.shading not in ("heatmap", "debug"):
            return none
        if self.scene is not None and any(b.name in self.undrawn for b in self.scene.liquid_bodies):
            return none
        if self.shading == "debug":
            return none if snap.points is None else (snap.points, snap.points_size, np.zeros(len(snap.points), np.float32))
        values = self.heat()[0].get("particles")
        return none if values is None else (*VM.water_dots(snap, self.heat_quantity), np.asarray(values, np.float32))

    def _draw_particles(self, view, light):
        dots, size, values = self._water_dots()
        if len(dots):
            deep = (0.18, 0.56, 0.95)
            self._sprites(dots, values, size, deep, deep, "fluid", "particles", view, light)

    def _draw_mpm(self, view, light):
        """Sand, snow and mud grains, each body in its material's colour."""
        snap = self.snapshot
        if snap is None or not getattr(snap, "mpm", None):
            return
        for pos, radius, c in self.grain_points():
            self._sprites(pos, None, radius, c, c, "mpm", "particles", view, light)

    def _draw_sand_grains(self, view, light):
        """Sand's render grains in the flat views, each between the material's two colours (display gamma)."""
        for pos, radius, rgb, shade, rgb2, _, _ in self.sand_grains():
            c1, c2 = _gamma(rgb), _gamma(rgb2)
            self._sprites(pos, shade, radius, self._colour(c1, "mpm"), self._colour(c2, "mpm"), "mpm", "grains",
                          view, light)

    def gas_volume(self) -> dict | None:
        """The snapshot's gas as a volume (gas_volume.py), or None when hidden or there is none."""
        snap = self.snapshot
        vol = getattr(snap, "gas_volume", None) if snap is not None else None
        if vol is None or not self.show_particles:
            return None
        if self.scene is not None and any(d.name in self.undrawn for d in getattr(self.scene, "gas_domains", ())):
            return None
        return vol

    def _gas_pass(self):
        from .film import software_device
        from .gas_volume import GasVolumePass

        if getattr(self, "_gas_vol_pass", None) is None:
            self._gas_vol_pass = GasVolumePass(self.device, software=software_device(self.device))
        return self._gas_vol_pass

    def _gas_flat(self, enc, x0: int, w: int, h: int) -> None:
        """Smoke and fire as a volume over a flat view (Solid, Wire, X-ray, Color): the raster pass is ended,
        the volume marched into the frame up to its depth, and the pass begun again loading what is there.
        Heatmap keeps per-voxel dots coloured by value (a data view)."""
        vol = self.gas_volume()
        eye, view, proj, _, _ = self._camera(w, h)
        forward, cone = np.asarray(self.camera.target, float) - eye, view_cone(self.camera.fov, w / h)
        weather = self.weather_view
        falls = bool(weather.drops(eye, forward, cone) or weather.flashes())
        if (vol is None and weather.clouds() is None and not falls) or self.shading == "heatmap":
            return
        from .gas_volume import GAS_COLOR_FLAT
        from .raster import vk_proj

        R = self.raster
        col, nrm, dep = self.targets
        R.end()
        k = GAS_COLOR_FLAT
        sky = tuple(0.35 * k * c for c in (1.0, 1.0, 1.0))
        inv_vp = np.linalg.inv(vk_proj(proj) @ view)
        weather.draw_clouds(enc, col, dep, (x0, self.pane_y, w, h), inv_vp, eye, LIGHT, (k, k, k), sky, linear=False)
        self._gas_pass().draw(enc, vol, col, dep, (x0, self.pane_y, w, h), inv_vp, eye, LIGHT, (k, k, k), sky, linear=False)
        R.begin(enc, col, nrm, dep, load=True)
        R.set_viewport(x0, w, self.pane_y, h)
        if falls:
            weather.draw_bolts(eye, lit=False)
            weather.draw_falling(eye, forward, cone, lit=False)

    def _draw_gas(self, view, light):
        snap = self.snapshot
        if snap is None or snap.gas_points is None or not len(snap.gas_points):
            return
        if self.scene is not None and any(d.name in self.undrawn for d in getattr(self.scene, "gas_domains", ())):
            return
        if self.shading != "heatmap" and getattr(snap, "gas_volume", None) is not None:
            return  # drawn as a volume (_gas_flat; Lit: film.py)
        heat = np.asarray(snap.gas_heat) * 1.5 / 0.85
        if self.shading == "heatmap":
            vals, _ = self.heat()
            if "gas" in vals:
                heat = np.asarray(vals["gas"])
        self._sprites(snap.gas_points, heat, 0.35 * snap.gas_voxel, (0.42, 0.42, 0.44), (1.0, 0.55, 0.15), "gas",
                      "gas", view, light)

    def _draw_debris(self, view, light):
        snap = self.snapshot
        if snap is None:
            return
        for pts, radius, deep, foam in ((getattr(snap, "debris", None), max(getattr(snap, "debris_size", 0.0), 0.003),
                                         (0.42, 0.41, 0.39), (0.62, 0.6, 0.57)),
                                        (getattr(snap, "dust", None), 0.004, (0.7, 0.68, 0.64), (0.85, 0.83, 0.8))):
            if pts is None or not len(pts):
                continue
            self._sprites(pts, None, radius, deep, foam, "rigid", None, view, light)

    # -- the 2D layer ------------------------------------------------------------------------------------------
    def _overlay_2d(self) -> bool:
        return bool(len(self.view_list) > 1 or self.looking_through() or self.camera_names() or MK.labels(self.scene, self.snapshot, self.unseen) or self.shader_check or self.field_label
                    or self.rendered_status() or (self.picture_ratio is not None and self.picture_ratio()))

    def picture_behind(self) -> str | None:
        """What a picture of the view shows while Rendered is not there yet, or None when it shows the shot as it is."""
        r = self._rendered
        if self.shading != "rendered" or r is None or not r.behind:
            return None
        return "Rendered is still being prepared: this is " + ("the plain view" if r.sv is None and not r.shows_last else "the shot before the last change")

    def rendered_status(self) -> str | None:
        """The line over Rendered while its scene is prepared, or why it couldn't start (None otherwise)."""
        r = self._rendered
        return r.status if r is not None and self.shading == "rendered" and r.sv is None else None

    def _paint_rendered_status(self, p, text: str) -> None:
        """Rendered's status: a small tag at the view's top left, over Solid's look."""
        f = QFont(self.font())
        p.setFont(f)
        x, y, vw, _h = self.view_rect()
        y += 0 if self.whole() else HEAD
        rect = QRectF(x + 12, y + 10, max(40.0, vw - 24.0), 60)
        bg = QColor(TOKENS["bg.panel"])
        bg.setAlpha(215)
        p.fillRect(QRectF(x + 8, y + 6, min(vw - 16.0, 9.0 * len(text) + 16), 26 if len(text) < 90 else 44), bg)
        p.setPen(QColor(TOKENS["text"]))
        p.drawText(rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, text)

    def _paint_2d(self, enc, col, width: int) -> None:
        """Shader Check's names and the field tool's tag: GPU text (vk/text.py: hinted glyphs from
        Qt's own rasteriser at device pixels), drawn by the same label code as the other viewports' QPainter."""
        if not self._overlay_2d():
            return
        from .text import GpuText, TextPainter

        p = TextPainter(width / max(1, self.width()))
        def one() -> None:
            if self.shader_check:
                self._label_shader_check(p, self.view_height())
            status = self.rendered_status()
            if status:
                self._paint_rendered_status(p, status)

        self.paint_views(p, one)
        self.paint_cameras(p)
        if self.field_label:
            self.paint_field_label(p)
        text = getattr(self, "_text", None)
        if text is None:
            text = self._text = GpuText(self.device)
        text.draw(enc, col, p)

    def _label_shader_check(self, painter, h):
        f = QFont(self.font())
        f.setPointSizeF(max(7.5, f.pointSizeF() - 1))
        painter.setFont(f)
        painter.setPen(QColor(TOKENS["vp.label"]))
        for x0, w in (self.view_span(),):
            _, view, proj, _, _ = self._camera(max(1, w), h)
            vp = proj @ view
            for name, c, r in self.shader_spheres():
                q = vp @ np.array([c[0], c[1], c[2] - r * 1.08, 1.0])
                if q[3] <= 1e-6:
                    continue
                x = x0 + (q[0] / q[3] * 0.5 + 0.5) * w
                y = (1.0 - (q[1] / q[3] * 0.5 + 0.5)) * h
                if 0 <= x - x0 <= w and 0 <= y <= h:
                    painter.drawText(int(x - 50), int(self.view_rect()[1] + y + 2), 100, 16, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                                     name.replace("_", " ").title())

    # -- interaction (same controls as the other viewports) ------------------------------------------------------
    def wheelEvent(self, e):  # noqa: N802
        self.zoom_wheel(e)

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() == Qt.Key.Key_Escape and self.cancel_handle_drag():
            return
        if e.key() == Qt.Key.Key_Escape and self.cancel_rendered():
            return
        if self.groom_key(e) or self.cloth_key(e):
            return
        if self.other_editors_key(e):
            return
        if self.on_view_key is not None and self.on_view_key(e):
            return
        if e.key() == Qt.Key.Key_F:
            self.frame_all()
        else:
            super().keyPressEvent(e)


def vulkan_available() -> bool:
    """True when the render device (Vulkan, a GPU or Mesa's lavapipe) can be made."""
    try:
        from .surface import render_device

        render_device()
        return True
    except Exception:  # noqa: BLE001
        return False


__all__ = ["VulkanViewport", "vulkan_available"]
