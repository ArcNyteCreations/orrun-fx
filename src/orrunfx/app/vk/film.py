# SPDX-License-Identifier: GPL-3.0-or-later
"""Lit on Vulkan: the viewport's film look (``shaders/film.slang``), the GL viewport's ``gl_film`` ported.

Per view: a shadow map from the key light (everything that casts: meshes, the traced field, particles as
spheres), the opaque scene in linear HDR (cyclorama sky, shadowed ground, PBR surfaces, the far tank walls), the
liquid as a screen-space surface (sphere depths and thickness, bilateral smoothing, then shading with refraction
and absorption, on the GPU in compute), the near tank walls, then AgX into the frame's 8-bit target with the
scene's depth (so selection, wires and handles drawn after still hide behind things). Small views render at 2x
and average down; at 1x a light FXAA stands in. Lights, sky, floor and exposure come from the scene's Look
(``orrunfx.look``), the data the renderer reads too.
"""

from __future__ import annotations

import os

import numpy as np

from ...weather.falling import view_cone
from .geometry import look_at
from .raster import State, film_block_defaults, vk_proj

# viewport-only settings (linear light, before AgX); the widget's film_look holds msaa / shadow / supersample
WATER_ABSORB = (6.0, 2.2, 1.2)  # per metre: red goes first, so deep water turns blue-green
WATER_SCATTER = (0.06, 0.22, 0.30)
SUPERSAMPLE_MAX_PX = 2560 * 1440


def ortho(l: float, r: float, b: float, t: float, n: float, f: float) -> np.ndarray:
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = 2 / (r - l), 2 / (t - b), -2 / (f - n)
    m[0, 3], m[1, 3], m[2, 3] = -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)
    return m


def shadow_offset(radius: float, shadow_n: int) -> float:
    """Normal offset (world units) that keeps lit surfaces from shadowing themselves: 1.5 shadow texels."""
    return max(1.5 * 2.0 * float(radius) / max(int(shadow_n), 1), 1e-4)


def light_radius(lo, hi, fallback: float) -> tuple[np.ndarray, float]:
    """Centre and radius the shadow map should cover."""
    if lo is None:
        return np.zeros(3), fallback
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return (lo + hi) / 2, max(0.5, float(np.linalg.norm(hi - lo)) * 0.6)


def software_device(device) -> bool:
    """True on a CPU Vulkan (lavapipe, SwiftShader): no supersampling unless asked for by name."""
    try:
        name = str(device.info.adapter_name).lower()
    except Exception:  # noqa: BLE001
        return False
    return any(k in name for k in ("llvmpipe", "lavapipe", "swiftshader", "software"))


class FilmPass:
    """The Lit pass's targets and state on one device (made on first use, resized with the view)."""

    def __init__(self, raster):
        from ...look import studio_look

        self.R = raster
        self.dev = raster.dev
        self.look = studio_look()
        self.key_point = (0.0, 0.0, 1.0)  # where the key is judged: the lit stage's centre, set each frame
        self.software = software_device(self.dev)
        self.size = (0, 0)
        self.shadow_n = 0
        self.t = {}
        self._kernels = {}
        from .night_view import NightPass

        self.night = NightPass(raster)

    # -- settings ----------------------------------------------------------------------------------------------
    def render_scale(self, w: int, h: int, settings: dict) -> int:
        on = os.environ.get("ORRUNFX_SUPERSAMPLE")
        want = settings.get("supersample", True) if on is None else on not in ("0", "", "false", "off")
        forced = on is not None and want
        return 2 if want and (forced or not self.software) and w * h <= SUPERSAMPLE_MAX_PX else 1

    def _key(self):
        """Lit's shadowed key: the brightest lamp at the stage centre, or a physical sky's sun when brighter."""
        key = self.look.key_light(self.key_point)
        w = self.look.world
        if w.kind == "sky":
            from ...look import lighting as LG
            from ...look import sky as S

            sun = S.sun_light(LG.sky_settings(w))
            if sun is not None and (key is None or sun["strength"] > sum(key[1]) / 3.0):
                d = sun["direction"]
                key = ((-d[0], -d[1], -d[2]), tuple(c * sun["strength"] for c in sun["color"]))
        return key

    def key_dir(self):
        key = self._key()
        return key[0] if key else (0.0, 0.0, 1.0)

    def key_col(self):
        key = self._key()
        return key[1] if key else (0.0, 0.0, 0.0)

    def sky(self):
        w = self.look.world
        k = w.strength
        if w.kind == "gradient":
            cols = (w.zenith, w.horizon, w.ground)
        elif w.kind in ("hdri", "sky"):  # their mean brightness, as a grey sky (Rendered draws the real one)
            from ...look import lighting as LG

            m = LG.hdri_mean(w.hdri) if w.kind == "hdri" else LG._sky_mean(LG.sky_settings(w)) / max(k, 1e-9)
            cols = ((m, m, m),) * 3
        else:
            cols = (w.color, w.color, w.color)
        return tuple(tuple(k * c for c in col) for col in cols)

    def cloud_sky(self) -> tuple[float, float, float]:
        """The sky's light on clouds: in its own blue, which makes up for the warmth of the sun on them."""
        w = self.look.world
        if w.kind == "sky":
            from ...look import lighting as LG

            return LG.sky_colour(LG.sky_settings(w))
        zen, hor, _ = self.sky()
        return ((zen[0] + hor[0]) / 2, (zen[1] + hor[1]) / 2, (zen[2] + hor[2]) / 2)

    # -- targets -----------------------------------------------------------------------------------------------
    def _targets(self, w: int, h: int, shadow_n: int) -> None:
        import slangpy as spy

        U = spy.TextureUsage
        dev = self.dev
        if (w, h) != self.size:
            def tex(fmt, extra=0):
                return dev.create_texture(format=fmt, width=w, height=h, usage=U.shader_resource | extra)

            self.t.update(
                hdr=tex(spy.Format.rgba16_float, U.render_target),
                nrm=tex(spy.Format.rgba16_float, U.render_target),
                depth=tex(spy.Format.d32_float, U.depth_stencil),
                comp=tex(spy.Format.rgba16_float, U.unordered_access | U.render_target),
                fz=tex(spy.Format.r32_float, U.render_target | U.unordered_access),
                fthick=tex(spy.Format.r32_float, U.render_target | U.unordered_access),
                fblur=tex(spy.Format.r32_float, U.unordered_access),
                fblur2=tex(spy.Format.r32_float, U.unordered_access),
                fdepth=tex(spy.Format.d32_float, U.depth_stencil))
            self.size = (w, h)
        if shadow_n != self.shadow_n:
            self.t["shadow"] = dev.create_texture(format=spy.Format.d32_float, width=shadow_n, height=shadow_n,
                                                  usage=U.depth_stencil | U.shader_resource)
            self.shadow_n = shadow_n

    def _kernel(self, name: str):
        k = self._kernels.get(name)
        if k is None:
            from .raster import SHADERS

            prog = self.dev.load_program(str(SHADERS / "film.slang"), [name])
            k = self._kernels[name] = (self.dev.create_compute_kernel(prog), prog)
        return k[0]

    def _dispatch(self, enc, name: str, block: str, vals: dict) -> None:
        import slangpy as spy

        w, h = self.size
        k = self._kernel(name)
        with enc.begin_compute_pass() as cp:
            cur = spy.ShaderCursor(cp.bind_pipeline(k.pipeline))
            g = cur["G"]
            for kk, v in self.R.film_block.items():
                g[kk] = v
            f = cur["F"]
            for kk, v in self.R._frame.items():
                f[kk] = v
            b = cur[block]
            for kk, v in vals.items():
                b[kk] = v
            cp.dispatch([w, h, 1])

    # -- the frame ----------------------------------------------------------------------------------------------
    def render(self, enc, vp, x0: int, w: int, h: int, what) -> None:
        """Draw Lit for the view at (x0, 0, w, h) of the frame (the widget's targets, which the raster pass is
        drawing into: it is ended here and begun again, loading what is there)."""
        import slangpy as spy

        R, view_widget = self.R, vp
        settings = view_widget.film_look
        ss = self.render_scale(w, h, settings)
        W, H = w * ss, h * ss
        shadow_n = int(os.environ.get("ORRUNFX_SHADOW_SIZE", 0)) or int(settings.get("shadow_size", 2048))
        if self.software:
            shadow_n = min(shadow_n, 2048)
        self._targets(W, H, shadow_n)
        cam = view_widget.camera
        eye, view, proj, near, far = view_widget._camera(w, h)
        tank = view_widget.scene.tank if view_widget.scene is not None else None
        centre, radius = light_radius(tank.lo if tank else None, tank.hi if tank else None,
                                      max(1.0, cam.distance * 0.8))
        if tank is None:
            b = view_widget.lit_bounds()
            if b is not None:
                centre, radius = light_radius(*b, 1.0)
            else:
                centre = np.asarray(cam.target, float)
        self.key_point = tuple(float(x) for x in np.asarray(centre, float))
        L = np.asarray(self.key_dir(), float)
        L /= np.linalg.norm(L)
        up = (0.0, 0.0, 1.0) if abs(L[2]) < 0.99 else (0.0, 1.0, 0.0)
        light_view = look_at(np.asarray(centre, float) + L * radius * 2.0, centre, up)
        light_proj = ortho(-radius, radius, -radius, radius, 0.01, radius * 4.0)
        light_vp = vk_proj(light_proj) @ light_view
        zen, hor, gnd = self.sky()
        vk_p = vk_proj(proj)
        floor = self.look.floor or self.look.material("concrete")
        f4 = spy.float4
        block = film_block_defaults(spy, self.t["shadow"], R.shadow_sampler(), R.no_wet_map())
        block.update({
            "light_vp": spy.float4x4(light_vp.astype(np.float32)),
            "inv_view_proj": spy.float4x4(np.linalg.inv(vk_p @ view).astype(np.float32)),
            "inv_view": spy.float4x4(np.linalg.inv(view).astype(np.float32)),
            "inv_proj": spy.float4x4(np.linalg.inv(vk_p).astype(np.float32)),
            "zenith": f4(*zen, 0), "horizon": f4(*hor, 0), "ground": f4(*gnd, 0),
            "key_dir": f4(*L, 0), "key_col": f4(*self.key_col(), 0),
            "absorb": f4(*WATER_ABSORB, 0), "scatter": f4(*WATER_SCATTER, 0),
            "ground_centre": f4(float(eye[0]), float(eye[1]), float(view_widget.ground_height()),
                                max(6.0, cam.distance * 6)),
            "ground_albedo": f4(*floor.base_color, 1.0 if view_widget.show_grid else 0.0),
            "proj_xy": f4(float(proj[0, 0]), float(proj[1, 1]), 1.0 / W, 1.0 / H),
            "shadow_texel": 1.0 / shadow_n, "shadow_offset": shadow_offset(radius, shadow_n),
            "exposure": float(self.look.exposure_scale() * 2.0 ** view_widget.weather_view.stops()), "fade": max(1.5, cam.distance * 1.2) * 4.0,
            "ss": int(ss), "fxaa": int(ss == 1), "has_shadow": 1,
            "studio": 0.0 if self.look.night is not None and self.look.night.enabled else 1.0})
        weather = view_widget.weather_view
        block.update(weather.wet_block(spy, self.dev), haze=weather.haze())
        key = self.key_col()  # (clouds are lit by the whole key; what lies under them by what gets through)
        block["sun_ground"] = weather.sun_share(centre, L)
        block["key_col"] = f4(*(c * block["sun_ground"] for c in key), 0)
        R.end()  # the widget's pass: Lit draws into its own targets first
        saved = (R._frame, R._viewport, R.size, R._formats)
        R.film_block = block
        try:
            # 1. shadow map: everything that casts
            R.begin_targets(enc, [], self.t["shadow"])
            R.set_camera(light_view, light_proj, centre + L * radius * 2.0, L)
            view_widget._film_draw(prog="depth", state=State(bias=2.0), what=tuple(x for x in what if x == "mesh"),
                                   shadow_dir=-L)
            count, pradius, pts = view_widget.fluid_points()
            if count:
                R.spheres(pts, None, pradius, (0, 0, 0), (0, 0, 0), (0, 0, 1), prog="sphere_shadow",
                          state=State(bias=2.0))
            grains = view_widget.grain_points()
            for gpts, gradius, _ in grains:
                R.spheres(gpts, None, gradius, (0, 0, 0), (0, 0, 0), (0, 0, 1), prog="sphere_shadow",
                          state=State(bias=2.0))
            R.end()
            # 2. the opaque scene in HDR
            R.begin_targets(enc, [self.t["hdr"], self.t["nrm"]], self.t["depth"])
            R.set_camera(view, proj, eye, L)
            R.fullscreen("sky", State(depth_test=False, depth_write=False, normals=False))
            self.night.draw(self.look, np.linalg.inv(vk_p @ view), 2.0 / (float(proj[0, 0]) * W), float(getattr(view_widget.snapshot, "time", 0.0) or 0.0), view_widget)
            if view_widget.floor_seen() and not view_widget.shows_sea():
                R._draw("ground", State(normals=False), 6, {})
            tank_model = None
            if tank is not None and view_widget.show_tank:
                lo, hi = np.array(tank.lo, float), np.array(tank.hi, float)
                tank_model = np.eye(4)
                tank_model[:3, :3] = np.diag((hi - lo) / 2)
                tank_model[:3, 3] = (lo + hi) / 2
                self._glass(tank_model, "front", 0.6)
            view_widget._film_draw(prog="lit", state=State(normals=False), what=what, look=self.look)
            for gpts, gradius, rgb in grains:  # rough (0.9) in the rng slot: sphere_lit_fs reads extra.z
                R.spheres(gpts, None, gradius, rgb, rgb, (0, 0, 1), rng=(0.9, 1.0), prog="sphere_lit",
                          state=State(normals=False))
            R.end()
            # 3. the liquid: sphere depths and thickness, smoothed, shaded over the scene into comp
            self._fluid(enc, pts if count else None, pradius, view, proj)
            # 3b. weather: the clouds, or the haze of falling drops; then the drops round the camera
            mid = tuple((a + b) / 2 for a, b in zip(zen, hor, strict=True))
            weather.draw_clouds(enc, self.t["comp"], self.t["depth"], (0, 0, W, H), np.linalg.inv(vk_p @ view), eye,
                                L, key, self.cloud_sky(), linear=True, floor=tuple(floor.base_color))
            if block["haze"] > 0.0:
                R.begin_targets(enc, [self.t["comp"]], self.t["fdepth"], load=True)
                R._draw("haze", State(blend=True, depth_test=False, depth_write=False), 3, {},
                        {"Z": {"depth": self.t["depth"]}})
                R.end()
            forward = np.asarray(cam.target, float) - eye
            cone = view_cone(cam.fov, W / H)
            if weather.drops(eye, forward, cone) or weather.flashes():
                R.begin_targets(enc, [self.t["comp"], self.t["nrm"]], self.t["depth"], load=True)
                R.set_camera(view, proj, eye, L)
                weather.draw_bolts(eye, lit=True)
                weather.draw_falling(eye, forward, cone, lit=True)
                R.end()
            # 3c. smoke and fire: a volume marched over comp up to the scene's depth (gas_volume.py)
            vol = view_widget.gas_volume()
            if vol is not None:
                view_widget._gas_pass().draw(
                    enc, vol, self.t["comp"], self.t["depth"], (0, 0, W, H), np.linalg.inv(vk_p @ view), eye, L,
                    key, mid, linear=True,
                    floor=tuple(floor.base_color))
            # 4. the near glass over comp, then AgX into the widget's target
            if tank_model is not None:
                R.begin_targets(enc, [self.t["comp"], self.t["nrm"]], self.t["depth"], load=True)
                R.set_camera(view, proj, eye, L)
                self._glass(tank_model, "back", 1.0)
                R.end()
        finally:
            R._frame, R._viewport, R.size, R._formats = saved
        col, nrm, dep = view_widget._targets
        R.begin(enc, col, nrm, dep, load=True)
        y0 = view_widget.pane_y
        R.set_viewport(x0, w, y0, h)
        R._draw("tonemap", State(depth_func="always"), 3, {},
                {"T": {"hdr": self.t["comp"], "depth": self.t["depth"], "origin": spy.int2(x0, y0),
                       "size": spy.int2(w, h)}})
        R.film_block = None

    def _glass(self, model, cull: str, strength: float) -> None:
        from .geometry import cube

        v, n = getattr(self, "_cube", None) or cube()
        self._cube = (v, n)
        self.R.mesh(v, n, model=model, prog="glass", extra=(strength, 0, 0, 0),
                    state=State(blend=True, depth_write=False, cull=cull, normals=False), keep=("cube", (v, n)))

    def _fluid(self, enc, pts, radius: float, view, proj) -> None:
        import slangpy as spy

        R, t = self.R, self.t
        W, H = self.size
        if pts is not None:
            fl = {"scene_depth": t["depth"], "thickness": 0, "pad": spy.float3(0, 0, 0)}
            R.begin_targets(enc, [t["fz"]], t["fdepth"])
            R.spheres(pts, None, radius, (0, 0, 0), (0, 0, 0), (0, 0, 1), prog="fluid_depth",
                      state=State(normals=False), blocks={"FL": fl})
            R.end()
            R.begin_targets(enc, [t["fthick"]], t["fdepth"])
            R.spheres(pts, None, radius, (0, 0, 0), (0, 0, 0), (0, 0, 1), prog="fluid_depth",
                      state=State(blend="add", depth_test=False, depth_write=False, normals=False),
                      blocks={"FL": {**fl, "thickness": 1}})
            R.end()
            size = spy.int2(W, H)
            plain = {"plain": 1, "world_radius": radius, "proj_scale": 0.0, "step_plain": 1.0, "size": size}
            self._dispatch(enc, "fluid_blur", "B", {"src": t["fthick"], "dst": t["fblur"], "dir": spy.int2(1, 0),
                                                    **plain})
            self._dispatch(enc, "fluid_blur", "B", {"src": t["fblur"], "dst": t["fthick"], "dir": spy.int2(0, 1),
                                                    **plain})
            bil = {"plain": 0, "world_radius": radius, "proj_scale": float(proj[1, 1]) * H * 0.5, "step_plain": 1.0,
                   "size": size}
            src = t["fz"]
            for _ in range(3):
                self._dispatch(enc, "fluid_blur", "B", {"src": src, "dst": t["fblur"], "dir": spy.int2(1, 0), **bil})
                self._dispatch(enc, "fluid_blur", "B", {"src": t["fblur"], "dst": t["fblur2"],
                                                        "dir": spy.int2(0, 1), **bil})
                src = t["fblur2"]
            depth = t["fblur2"]
        else:
            enc.clear_texture_float(t["fblur2"], clear_value=spy.float4(0, 0, 0, 0))
            depth = t["fblur2"]
        self._dispatch(enc, "fluid_shade", "S", {
            "scene": t["hdr"], "depth": depth, "thick": t["fthick"], "dst": t["comp"], "lin": R.sampler,
            "size": spy.int2(W, H), "shadow_offset": max(radius * 3.0, 0.004), "pad": 0.0})

