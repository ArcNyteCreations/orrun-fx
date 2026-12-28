# SPDX-License-Identifier: GPL-3.0-or-later
"""Film mode on Slang: ``FilmRenderer(scene, api)`` renders what the retired Warp renderer rendered for film
(meshes, emissive triangles, point/spot/area lamps and the sun, Principled or Lambert materials, subsurface and
biophysical skin, field stores with their FR2/FR3/FR6 tiles, detail-recipe relief and hero instances, one volume,
light passes and light groups, FR8 strand hair and FR9 posed bodies through shells) with the same sample streams, so
they compare image for image with its frozen pictures. Splats are import/export only. ``film.slang`` is the kernel.

Scene data goes to the one parameter block R (res.slang): ``empty_arrays`` are the defaults every Slang program
binds (the FR1 core too), ``FilmRenderer._extra`` fills them from the scene.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
import slangpy as spy

from .. import matgraph, night
from ..motion import shutter_of
from ..scene import used_points
from ..volume import moves as volume_moves
from .backend import is_cpu_adapter
from .renderer import AS_IN, DISPATCH_W, QUICK_R, SlangRenderer, _aabb_blas, _build, _tlas, kept_pipeline, kept_program

NF = 16  # float channel slots per instance (field_layout.NF)
SCENE_MASK, SHELL_MASK, HERO_MASK, LAMP_MASK = 0x01, 0x02, 0x04, 0x08  # field.slang (SHELL = MASK_SHELL)
MOTRI_MASK = 0x10  # motion blur: moving mesh triangles (field.slang)
SOLID_MASK = 0x20  # motion blur: moving solid pieces, each in its cell (scene.slang solid_hit)
APRON3 = 729
PASS_NAMES = ("emit", "env", "diff_direct", "diff_indirect", "gloss_direct", "gloss_indirect", "trans_direct",
              "trans_indirect", "volume_direct", "volume_indirect")  # render.LIGHT_PASS_NAMES

LAMP_DT = np.dtype([("sun_dir", "<f4", 4), ("sun_rgb", "<f4", 4), ("sun_spec", "<f4", 4), ("sun_on", "<i4"),
                    ("sun_lg", "<i4"), ("sun_kind", "<i4"), ("n_lamp_tris", "<i4"), ("lamp_base", "<i4"),
                    ("n_lights", "<i4"), ("p_sun", "<f4"), ("env_lg", "<i4"), ("lt_depth", "<i4"),
                    ("env_kind", "<i4"), ("p_env", "<f4"), ("pad", "<i4"), ("env_rot", "<f4", 4),
                    ("env_dim", "<i4", 4)])
VOL_DT = np.dtype([(k, "<f4", 4) for k in ("org",)] + [("lo", "<i4", 4), ("dim", "<i4", 4)]
                  + [(k, "<f4", 4) for k in ("col", "kab", "col_c", "sac_c", "tint", "tint_c")])
HERO_DT = np.dtype([(k, "<f4", 4) for k in ("clo", "chi", "org", "wlo", "whi")]
                   + [("priority", "<i4"), ("pad0", "<i4"), ("pad1", "<i4"), ("pad2", "<i4")])
STORELV_DT = np.dtype([("t0", "<i4", 4), ("t1", "<i4", 4), ("cl0", "<i4", 4), ("cl1", "<i4", 4), ("info", "<f4", 4)])
assert LAMP_DT.itemsize == 128 and VOL_DT.itemsize == 144 and HERO_DT.itemsize == 96 and STORELV_DT.itemsize == 80


def empty_arrays() -> dict[str, np.ndarray]:
    """One-row stand-ins for every film-mode buffer of SceneRes (what a scene without them binds)."""
    f4 = np.zeros((1, 4), np.float32)
    lamps = np.zeros(1, LAMP_DT)
    lamps["sun_dir"] = (0.0, 0.0, 1.0, 1.0)
    lamps["p_sun"] = 1.0
    lamps["sun_lg"] = lamps["env_lg"] = -1
    return {
        "g_verts": np.array([[1e6, 1e6, 1e6, 0.0]], np.float32), "g_tris": np.zeros((1, 4), np.int32),
        "g_verts_mo": f4, "g_vn": f4, "g_mo_tri": np.zeros(1, np.int32), "g_so_tri": np.zeros(1, np.int32), "g_so_m": f4,
        "g_cp_i": np.array([[0, -1, 0, 0]], np.int32), "g_cp_m": np.zeros((3, 4), np.float32), "g_cp_v": f4,
        "g_tri_area": np.ones(1, np.float32), "g_tri_pmf": np.zeros(1, np.float32),
        "g_light_tri": np.zeros(1, np.int32), "g_lt_lo": f4, "g_lt_hi": f4, "g_lt_power": np.zeros(1, np.float32),
        "g_lt_link": np.array([[-1, -1, -1, 0]], np.int32), "g_lt_leaf_of": np.zeros(1, np.int32),
        "g_lt_light_of_tri": np.full(1, -1, np.int32), "g_mat_emit": f4, "g_mat_espec": f4,
        "g_mat_info": np.array([[-1, 0, 0, 0]], np.int32), "g_spot_a": np.array([[0, 0, 0, -2.0]], np.float32),
        "g_spot_b": f4, "g_lamps": lamps, "g_lx": f4,
        "g_mat_sss": np.array([[0.0, 1.4, 1.0, 0.0]], np.float32), "g_mat_sss_r": np.ones((1, 4), np.float32),
        "g_mat_ska": f4, "g_mat_skb": f4, "g_skin_ta": np.zeros((2, 4), np.float32),
        "g_skin_tb": np.ones((2, 4), np.float32), "g_skin_epi": np.zeros((2, 4), np.float32),
        "g_f_r": np.zeros(NF, np.int32), "g_f_t0": np.zeros(NF, np.int32), "g_tex_f3": np.zeros(3, np.float16),
        "g_tex_ph": np.zeros(1, np.float32), "g_b_dh": np.zeros((1, 2), np.float32),
        "g_inst_sg": np.zeros((1, 2), np.int32), "g_sg_p": f4, "g_sg_n": f4,
        "g_b_cr": np.zeros((1, 2), np.int32), "g_cr_idx": np.zeros(1, np.int32), "g_cr_a": f4, "g_cr_b": f4,
        "g_cr_dw": f4,
        "g_hero": np.zeros(1, HERO_DT), "g_heroes": np.zeros(1, np.int32), "g_store_lv": np.zeros(1, STORELV_DT),
        "g_cl_apron": np.zeros(APRON3, np.float16),
        "g_vol": np.zeros(1, VOL_DT), "g_vol_leaf": np.full(1, -1, np.int32), "g_vol_maj": np.zeros(1, np.float32),
        "g_vol_dens": np.zeros(1, np.float32), "g_vol_temp": np.zeros(1, np.float32),
        "g_vol_flame": np.zeros(1, np.float32), "g_bb_tab": np.zeros((2, 4), np.float32),
        "g_wet_info": np.zeros((3, 4), np.float32), "g_wet": np.zeros((1, 2), np.float32),
        "g_gl_a": f4, "g_gl_b": f4, "g_gl_va": f4, "g_gl_vb": f4, "g_gl_c": f4, "g_gl_e": f4,
        "g_en_tri": np.zeros((1, 4), np.int32), "g_en_v": f4, "g_en_n": f4, "g_en_p": f4,
        "g_en_s": np.zeros((7, 4), np.float32), "g_en_hit": np.zeros((2, 4), np.float32),
        "g_vol_fx": np.zeros((4, 4), np.float32), "g_vol_glow": np.zeros(1, np.float32),
        "g_vol_rgb": np.zeros((2, 4), np.float32), "g_vol_lp": np.zeros(1, np.float32), "g_vol_vel": np.zeros((1, 2), np.uint32), "g_vol_lc": np.zeros(1, np.float32),
        "g_vol_li": np.zeros((1, 2), np.int32),
        "g_hole": np.zeros((7, 4), np.float32), "g_stars": np.zeros((3, 4), np.float32),
        "g_night": np.zeros((9, 4), np.float32), "g_night_star": f4, "g_night_cell": np.zeros(1, np.int32),
        "g_night_map": np.zeros(1, np.uint32),
        "g_portal": np.zeros((1, 4), np.float32), "g_cam": np.zeros((1, 4), np.float32),
        "g_vis": np.zeros((1, 4), np.int32), "g_line": np.zeros((2, 4), np.float32), "g_film_a": np.zeros((1, 4), np.float32),
        "g_mg_m": np.full((1, 4), -1, np.int32), "g_mg_u": np.zeros(1, np.float32), "g_mg_v": np.zeros(1, np.int32), "g_mg_a": f4,
        "g_cmf": np.zeros((2, 4), np.float32), "g_d65": np.zeros(2, np.float32),
        "g_mat_refl": f4, "g_mat_sss_rc": f4, "g_env_spec": np.zeros((4, 4), np.float32), "g_tex_coef": f4,
        "g_sp": np.zeros((6, 4), np.float32),
        "g_passes": np.zeros((1, 4), np.float32), "g_lg": np.zeros((1, 4), np.float32), "g_guide": np.zeros((1, 4), np.float32),
        "g_half": np.zeros((1, 4), np.float32), "g_active": np.zeros(1, np.int32),
        "g_sky": np.zeros((4, 4), np.float32),
        "g_env_tex": f4, "g_env_marg": np.zeros(2, np.float32), "g_env_cond": np.zeros(2, np.float32),
    }


def _f4(a, w=0.0) -> np.ndarray:
    a = np.asarray(a, np.float64).reshape(-1, 3)
    return np.concatenate([a, np.full((len(a), 1), w)], 1).astype(np.float32)


def _tree_depth(parent: np.ndarray) -> int:
    """Most edges from any node up to the root (parent -1)."""
    depth = np.zeros(len(parent), np.int64)
    for k in range(len(parent)):  # nodes are few (2 x lights); a plain walk is fine
        d, q = 0, int(parent[k])
        while q >= 0:
            d, q = d + 1, int(parent[q])
        depth[k] = d
    return int(depth.max()) if len(depth) else 0


def _tri_blas(device, verts: np.ndarray, tris: np.ndarray, opaque: bool = True):
    # only the vertices these triangles use (lavapipe's BLAS build crashes on a few triangles over a large shared
    # vertex buffer); triangle order, so primitive indices, stay
    used, local = used_points(tris)
    verts = np.asarray(verts)[used]
    tris = local.reshape(-1, 3)
    vb = device.create_buffer(usage=AS_IN, data=np.ascontiguousarray(verts, np.float32))
    ib = device.create_buffer(usage=AS_IN, data=np.ascontiguousarray(tris, np.uint32).ravel())
    g = spy.AccelerationStructureBuildInputTriangles()
    g.vertex_buffers = [spy.BufferOffsetPair(vb)]
    g.vertex_format = spy.Format.rgb32_float
    g.vertex_count = len(verts)
    g.vertex_stride = 12
    g.index_buffer = spy.BufferOffsetPair(ib)
    g.index_format = spy.IndexFormat.uint32
    g.index_count = int(tris.size)
    g.flags = spy.AccelerationStructureGeometryFlags.opaque if opaque else spy.AccelerationStructureGeometryFlags.none
    d = spy.AccelerationStructureBuildDesc()
    d.inputs = [g]
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.bottom_level), [vb, ib]


def light_arrays(r, scene, geo, a: dict) -> None:
    """Triangles (scene meshes, then the lamp meshes of ``geo = scene.with_lamp_geometry()``), the emissive
    triangles NEE picks and their light tree, emission, spots, subsurface and skin per material, and the sun, into
    the film block's arrays ``a`` (from ``empty_arrays``); sets ``r.lamp_base``, ``r._tri``, ``r.n_lights``,
    ``r.lt_depth``, ``r.light_groups``, ``r.has_lamps``, ``r.has_sss``. Film mode and the real-time core share it."""
    from .. import principled as principled_mod
    from .. import skin as skin_mod
    from .. import spectral as sp
    from ..lights import build_light_tree

    us = float(getattr(scene, "unit_scale", 1.0))
    # triangles: scene meshes, then the lamp meshes (Scene.with_lamp_geometry appends them last)
    verts, tris, mats = scene.merged_triangles()
    is_lamp = np.isin(mats, sorted(geo.one_sided)) if len(mats) else np.zeros(0, bool)
    r.lamp_base = int(len(tris) - is_lamp.sum())
    if not is_lamp[r.lamp_base:].all():
        raise AssertionError("lamp triangles must come last")
    r.proxy_base = int(len(tris) - np.isin(mats, sorted(geo.proxies)).sum()) if len(mats) else 0  # (the last ones)
    r._tri = (np.asarray(verts, np.float64), np.asarray(tris, np.int64))
    if len(tris):
        e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
        e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        # float32 as render.py, so both pick the same lights
        emit = np.array([sp.emission_rgb(m) for m in scene.materials], np.float32)
        lum = emit @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        power = area * lum[mats]
        at = 0
        for m in scene.meshes:  # copies: their triangles are known only where the shape stands, so no light sample picks them
            if m.copies is not None:
                power[at:at + len(m.triangles)] = 0.0
            at += len(m.triangles)
        # Spots are picked by the sphere's full power, as the FR1 core: a pick weighted by the cone's share drifted film
        # 2% from FR1 on the lamps scene (test_slang_rt_lights). Narrow spots in fog get their samples from the
        # equiangular fog sample instead (VOL_EQUI).
        light_idx = np.nonzero(power > 0)[0]
        pmf = np.zeros(len(tris), np.float32)
        if len(light_idx):
            pmf[light_idx] = power[light_idx] / power[light_idx].sum()
        r.n_lights = int(len(light_idx))
        a["g_verts"] = _f4(verts)
        tr4 = np.zeros((len(tris), 4), np.int32)
        tr4[:, :3] = tris
        tr4[:, 3] = mats
        a["g_tris"] = tr4
        if any(m.normals is not None for m in scene.meshes):
            a["g_vn"] = _f4(np.concatenate([np.zeros((len(m.vertices), 3)) if m.normals is None else m.normals
                                            for m in scene.meshes]))
        a["g_tri_area"] = np.maximum(area, 1e-20).astype(np.float32)
        a["g_tri_pmf"] = np.where(is_lamp, -pmf, pmf).astype(np.float32)
        if r.n_lights:
            a["g_light_tri"] = light_idx.astype(np.int32)
            lv = verts[tris[light_idx]]
            lt = build_light_tree(lv.mean(1), lv.min(1), lv.max(1), pmf[light_idx].astype(np.float64), len(tris),
                                  light_idx.astype(np.int64))
            a["g_lt_lo"] = _f4(lt["lo"])
            a["g_lt_hi"] = _f4(lt["hi"])
            a["g_lt_power"] = lt["power"]
            link = np.zeros((len(lt["child_a"]), 4), np.int32)
            link[:, 0], link[:, 1], link[:, 2] = lt["child_a"], lt["child_b"], lt["parent"]
            a["g_lt_link"] = link
            r.lt_depth = _tree_depth(link[:, 2])
            a["g_lt_leaf_of"] = lt["leaf_of"]
            a["g_lt_light_of_tri"] = lt["light_of_tri"]
    else:
        r.n_lights = 0
    # materials: emission, light groups, spots, subsurface, skin
    ms = scene.materials
    r.light_groups = scene.light_groups()
    gidx = {g: i for i, g in enumerate(r.light_groups)}
    a["g_mat_emit"] = _f4([sp.emission_rgb(m) for m in ms])
    info = np.zeros((len(ms), 4), np.int32)
    info[:, 0] = [gidx.get(m.lightgroup, -1) for m in ms]
    info[sorted(geo.proxies), 2] = 1
    a["g_mat_info"] = info
    sa = np.zeros((len(ms), 4), np.float32)
    sa[:, 3] = -2.0
    sb = np.zeros((len(ms), 4), np.float32)
    for m, (direction, cos_half, smooth, centre) in geo.spot.items():
        sa[m] = (*direction, cos_half)
        sb[m] = (*centre, min(smooth, 1e30))
    for m, (direction, tan_half, norm) in getattr(geo, "spread", {}).items():  # area Spread (lamp_factor)
        sa[m] = (*direction, -3.0)
        sb[m] = (min(tan_half, 1e30), min(norm, 1e30), 0.0, 0.0)
    a["g_spot_a"], a["g_spot_b"] = sa, sb
    sss = np.zeros((len(ms), 4), np.float32)
    for i, m in enumerate(ms):
        sss[i, :3] = (m.subsurface, m.subsurface_ior, m.subsurface_roughness)
        if m.bsdf is not None:
            sss[i, 1] = principled_mod.specular_eta(m.bsdf)
            sss[i, 2] = m.bsdf.roughness ** 2
    a["g_mat_sss"] = sss
    a["g_mat_sss_r"] = _f4([m.subsurface_radius for m in ms])
    ska, skb = skin_mod.skin_arrays([m.skin for m in ms], us)
    a["g_mat_ska"] = ska.astype(np.float32)
    a["g_mat_skb"] = skb.astype(np.float32)
    tab = skin_mod.tables(us, getattr(scene, "skin_model", "layered"))
    # a = (baseline, eumelanin, pheomelanin, epidermis reduced scattering: 0 = the "absorbing" model)
    # b = (oxy-blood, deoxy-blood, dermis reduced scattering, how much of the epidermis scatters)
    a["g_skin_ta"], a["g_skin_tb"] = tab[:, [0, 1, 2, 6]].copy(), tab[:, [3, 4, 5, 7]].copy()
    a["g_skin_epi"] = skin_mod.epidermis_buffer()
    # lamps and the sun
    lamps = a["g_lamps"]
    sun = geo.sun
    lamps["sun_on"] = int(sun is not None)
    if sun is not None:
        lamps["sun_dir"] = (*map(float, sun["dir"]), float(sun["cos"]))
        lamps["sun_rgb"] = (*map(float, sun["rgb"]), float(sun["pdf"]))
        lamps["sun_lg"] = int(gidx.get(sun["lightgroup"], -1))
    lamps["n_lamp_tris"] = r.proxy_base - r.lamp_base  # (film: no ray meets a stand-in for glowing things)
    lamps["lamp_base"] = r.lamp_base
    lamps["n_lights"] = r.n_lights
    lamps["lt_depth"] = getattr(r, "lt_depth", 0)
    lamps["p_sun"] = 0.5 if r.n_lights > 0 else 1.0
    lamps["env_lg"] = int(gidx.get(scene.environment_lightgroup, -1))
    env_map = getattr(r, "_env_map", None)  # FilmRenderer: the HDRI world (the real-time core has none yet)
    if env_map is not None:
        env_map(scene, a, lamps)
    r.has_lamps = bool(geo.one_sided or geo.sun is not None)
    r.has_sss = bool((sss[:, 0] > 0).any() or (skb[:, 2] > 0).any())
    r.has_skin = bool((skb[:, 2] > 0).any())  # biophysical (layered) skin: its code costs ~90 registers


def _half3(v: np.ndarray) -> np.ndarray:
    """Three numbers as halves in two words."""
    h = np.concatenate([v.reshape(-1, 3), np.zeros((v.size // 3, 1), np.float32)], 1).astype(np.float16)
    return np.ascontiguousarray(h).view(np.uint32).reshape(-1, 2)


class RenderAborted(RuntimeError):
    """FilmRenderer.abort said stop during a sliced render."""


def whole_width(camera) -> int:
    """How many pixels wide the whole picture is: more than the camera's own when it renders a part of it."""
    region = getattr(getattr(camera, "film", None), "region", None)
    return max(int(region[2] if region else camera.width), 1)


def _moves(scene) -> bool:
    """Whether ``scene`` has a shutter and anything that moves during it."""
    if float(getattr(scene, "shutter", 0.0) or 0.0) <= 0.0:
        return False
    if getattr(scene, "camera_prev", None) is not None or getattr(scene, "camera_next", None) is not None:
        return True
    if any(f.matrix_prev is not None or f.matrix_next is not None for f in scene.fields):
        return True
    if any(getattr(f.shell, "prev", None) is not None or getattr(f.shell, "next", None) is not None
           for f in scene.fields if getattr(f, "shell", None) is not None):
        return True
    if any(getattr(st, "points_prev", None) is not None or getattr(st, "points_next", None) is not None
           for st in getattr(scene, "strands", [])):
        return True
    if any(np.any(g.va) or np.any(g.vb) for g in getattr(scene, "glows", [])):
        return True
    if any(volume_moves(v) for v in getattr(scene, "volumes", [])):
        return True
    return any(getattr(m, "vertices_prev", None) is not None or getattr(m, "vertices_next", None) is not None or getattr(m, "copy_move", None) is not None
               for m in scene.meshes)


def _swept_tris(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The boxes that hold moving triangles all shutter long, from their corners (keys, triangles, 3, 3)."""
    lo, hi = corners.min((0, 2)), corners.max((0, 2))
    pad = 1e-5 * np.maximum(np.abs(lo).max(1), np.abs(hi).max(1))[:, None] + 1e-7
    return (lo - pad).astype(np.float32), (hi + pad).astype(np.float32)


class FilmRenderer(SlangRenderer):
    """``Renderer``'s film path on Slang. ``passes``: light passes and light groups (``light_passes``,
    ``light_group_images``), as ``Renderer(passes=True)``."""

    def __init__(self, scene, api: str = "vulkan", device=None, passes: bool = False, spectral: bool = False,
                 guides: bool = False,
                 field_normals: str = "smooth", field_seam: float | None = None, field_ao: bool = False,
                 field_filter: str | None = None, textures: str = "full", texture_budget: int | None = None,
                 ntc_settings=None, log=lambda _s: None):
        self.spectral = bool(spectral)  # hero wavelengths, XYZ out (render_spectral_kernel)
        self.use_passes = int(bool(passes))
        # the denoiser's guides from the film samples' own first hits (no separate first-hit program to compile, as the
        # progressive preview wants); off for spectral renders
        # motion blur (motion.py): the guides then come from the film samples too, so they blur with the picture
        self.has_motion = _moves(scene)
        # (and with a black hole, stars or glowing things: a separate first-hit pass sees none of them)
        effects = getattr(scene, "hole", None) is not None or getattr(scene, "stars", None) is not None \
            or getattr(scene, "night", None) is not None \
            or bool(getattr(scene, "glows", None)) or bool(getattr(scene, "energy", None))
        self.use_guides = int((bool(guides) or self.has_motion or effects) and not spectral)
        self._src = scene
        geo = scene.with_lamp_geometry(air=True)
        self._geo = geo
        super().__init__(geo.scene, api, device=device, field_normals=field_normals, field_seam=field_seam,
                         field_ao=field_ao, field_filter=field_filter, textures=textures,
                         texture_budget=texture_budget, ntc_settings=ntc_settings, log=log)

    # -- what it takes ----------------------------------------------------------------------------------------------
    def _check(self, scene) -> None:
        if scene.gaussians is not None and len(scene.gaussians):
            raise ValueError("Slang film mode renders no splats (splats are import/export only)")
        for f in scene.fields:
            if getattr(f, "shell", None) is not None and int(getattr(f, "priority", 0)) > 0:
                raise ValueError(f"field {f.name}: a hero instance can't ride a shell (posed body) yet")
        for f in scene.fields:
            if scene.materials[f.material].is_emissive:
                raise ValueError(f"field {f.name}: field surfaces can't be lights yet; use a mesh or a lamp")

    # -- scene arrays ------------------------------------------------------------------------------------------------
    def _extra(self, scene, arrays: dict, stores: dict) -> None:
        a = empty_arrays()
        light_arrays(self, scene, self._geo, a)
        ms = scene.materials
        us = float(getattr(scene, "unit_scale", 1.0))
        sss = a["g_mat_sss"]
        self.has_mat = any(m.bsdf is not None for m in ms)
        self._fields_fr6(scene, a, stores, us)
        self._motion(scene, arrays, a)
        self._volume(scene, a, us)
        self._lamp_fx(scene, a)
        self._wet(scene, a)
        self._hole(scene, a)
        self._glow(scene, a)
        self._graph(scene, a)
        self._copies(scene, a)
        self._film_camera(scene, a)
        self._controls(scene, a, arrays)
        if self.spectral:
            self._spectral(scene, a, arrays, sss)
        # passes
        npix = self.width * self.height if hasattr(self, "width") else scene.camera.width * scene.camera.height
        self.n_groups = len(self.light_groups)
        if self.use_passes:
            a["g_passes"] = np.zeros((len(PASS_NAMES) * npix, 4), np.float32)
            a["g_lg"] = np.zeros((max(self.n_groups, 1) * npix, 4), np.float32)
        if self.use_guides:
            a["g_guide"] = np.zeros((2 * npix, 4), np.float32)
        if self.has_alpha:
            a["g_film_a"] = np.zeros((3 * npix, 4), np.float32)
        a["g_half"] = np.zeros((npix, 4), np.float32)  # adaptive sampling (render settings)
        a["g_active"] = np.zeros(npix, np.int32)
        arrays.update(a)
        cam = scene.camera
        self._px = 2.0 * math.tan(math.radians(cam.fov_deg) / 2) / whole_width(cam)
        thin = any(m.bsdf is not None and m.bsdf.thin_walled and m.bsdf.transmission_weight > 0
                   for m in scene.materials)
        # OpenPBR geometry_opacity tiles: rays and shadow rays step through cut-outs the way they pass thin walls
        thin = thin or any("openpbr_mask" in getattr(f.bricks.levels[0], "tiles", {}) for f in scene.fields) \
            or any(m.bsdf is not None and getattr(m, "opacity", 1.0) < 1.0 for m in scene.materials)
        thin = thin or any(g is not None and g.passes for g in matgraph.graphs(scene))
        self._flags = {"g_n_hero": self.n_hero, "g_use_passes": self.use_passes, "g_use_guides": self.use_guides,
                       "g_px_angle": self._px,
                       "g_has_vn": int(any(m.normals is not None for m in scene.meshes)), "g_thin": int(thin)}

    def _film_camera(self, scene, a: dict) -> None:
        """The film camera's rows (lens.py). Its kind of ray is compiled in only for a camera that needs it."""
        from .. import lens as L

        film = scene.camera.extra()
        self.has_film_camera, self._camera_code = film is not None, ""
        self._cam_size = 0 if film is None else len(L.rows(scene.camera))
        if film is not None:
            a["g_cam"] = L.rows(scene.camera)
            self._camera_code = film.code if film.kind == "custom" else ""

    def look_from(self, scene) -> bool:
        """Draw ``scene`` from here on, when it differs from the one drawn in its cameras alone (the frames of a flight
        through a wood, a second camera, the other eye): everything on the card stays, the samples start over. False, with
        nothing changed: it differs in more, and needs a renderer of its own."""
        from .. import motion as M
        from .renderer import _same, _same_but_tiles

        src = self._src
        a, b = src.camera, scene.camera
        if (int(b.width), int(b.height)) != (self.width, self.height) or _moves(scene) != self.has_motion:
            return False
        if self.has_lines and (a.fov_deg, whole_width(a)) != (b.fov_deg, whole_width(b)):  # drawn lines are that many pixels wide
            return False
        if not _same_but_tiles(src, scene) or not _same([f.bricks for f in src.fields], [f.bricks for f in scene.fields]):
            return False
        if not self.move_camera(scene.camera):
            return False
        for sc in {id(x): x for x in (self.scene, self._geo.scene)}.values():
            sc.camera, sc.camera_prev, sc.camera_next = scene.camera, scene.camera_prev, scene.camera_next
        self._src = scene
        self._cam_keys = M.camera_keys(scene)
        return True

    def move_camera(self, cam) -> bool:
        """Look through ``cam`` from here on (same picture size); its samples start over. False: this camera needs a
        renderer of its own, because it has other code or tables."""
        from .. import lens as L

        film = cam.extra()
        rows = None if film is None else L.rows(cam)
        code = film.code if film is not None and film.kind == "custom" else ""
        if (film is not None) != self.has_film_camera or code != self._camera_code \
                or (0 if rows is None else len(rows)) != self._cam_size:
            return False
        self.scene.camera = cam
        if rows is not None:
            self.bufs["g_cam"].copy_from_numpy(rows.reshape(-1))
        self.reset()
        return True

    def _controls(self, scene, a: dict, arrays: dict) -> None:
        """Visibility, holdouts, catchers, light linking, drawn lines and the light-path settings (controls.py)."""
        from .. import controls as C

        ctl = getattr(scene, "controls", None) or C.Controls()
        rows = C.table(scene)
        bits = [r[0] for r in rows]
        self.has_catcher = any(b & C.CATCHER for b in bits)
        self.has_vis = self.has_shares or any((b & (63 | C.NO_SHADOW | C.SHOWN)) or r[1] != -1 or r[2] != -1 for b, r in zip(bits, rows, strict=True))
        self.has_shown = any(b & C.SHOWN for b in bits)
        self.has_alpha = bool(ctl.transparent or self.has_catcher or any(b & C.HOLDOUT for b in bits))
        self.has_ctl = ctl.limits_paths
        self.controls = ctl
        if self.has_vis or self.has_alpha:
            a["g_vis"] = np.asarray(rows, np.int32)
            if any(len(st) for st in scene.strands):
                row = 1 + len(scene.materials) + np.repeat(np.arange(len(scene.strands)), [len(st) for st in scene.strands])
                arrays["g_st_hair2"][:, 3] = row
        if ctl.min_bounces > 0:
            self.rr_start = int(ctl.min_bounces) + 1
        lines = [m.line for m in scene.materials]
        self.has_lines = any(ln is not None and ln.width > 0 for ln in lines)
        self.line_px = 0.0
        if self.has_lines:
            t = np.zeros((2 + 2 * len(lines), 4), np.float32)
            t[0, 0] = -1  # (strands draw no lines)
            px = 2.0 * math.tan(math.radians(scene.camera.fov_deg) / 2) / whole_width(scene.camera)
            for i, ln in enumerate(lines):
                t[3 + 2 * i, 3] = i if ln is None or ln.group < 0 else -2 - ln.group  # (never a material's own number)
                if ln is None or ln.width <= 0:
                    continue
                t[2 + 2 * i] = (*ln.colour, 0.5 * ln.width * px)
                t[3 + 2 * i, :3] = (float(ln.outline), math.cos(math.radians(ln.crease)) if ln.crease < 180 else -2.0, ln.fold)
            self.line_px = float(t[2::2, 3].max())
            a["g_line"] = t

    def _control_frame(self) -> dict:
        from .. import controls as C

        c = self.controls
        most = 1 << 20

        def lim(v) -> int:
            return most if v is None else int(v)

        flags = (0 if c.reflective_caustics else 1) | (0 if c.refractive_caustics else 2) | (4 if c.transparent else 0) \
            | (8 if c.transparent_glass else 0) | (16 if self._catch_only else 0)
        assert C.CATCHER == 128
        return {"ctl0": spy.int4(lim(c.diffuse), lim(c.glossy), lim(c.transmission), lim(c.volume)),
                "ctl1": spy.int4(lim(c.transparency), int(c.ao_bounces), flags, 0),
                "ctl2": spy.float4(float(c.light_threshold), 1.0 / c.filter_glossy if c.filter_glossy > 0 else 0.0,
                                   float(c.ao_distance), float(c.ao_factor)),
                "ctl3": spy.float4(float(c.glass_roughness), self.line_px, 0.0, 0.0)}

    _catch_only = False  # this pass sees shadow catchers and lights alone (render: what a catcher would look like empty)

    def _graph(self, scene, a: dict) -> None:
        """Looks made of nodes (matgraph.py)."""
        self.graph_name, self.graph_code, which = matgraph.program(scene)
        self._per_copy: list = []
        if self.graph_name:
            a.update(matgraph.arrays(scene, which, self._per_copy))
            self.has_sss = self.has_sss or any(g is not None and g.subsurface for g in matgraph.graphs(scene))

    solid_pieces = True  # off: every moving triangle has its own box, also those of solid pieces (tests, timing)

    def _motion(self, scene, arrays: dict, a: dict) -> None:
        """Motion blur keys (motion.py): each moving field instance's transform keys over the shutter (InstInfo.fx.z =
        its row + 1 in g_inst_mo), moving mesh vertices' keys (g_verts w = row + 1 in g_verts_mo; their triangles
        become swept boxes, ``_accel``) and the camera's (FilmFrame cam_m*)."""
        from .. import motion as M

        self._mo_tris = self._mo_all = np.zeros(0, np.int64)
        self._solids = None
        self._mo_copies: dict[int, np.ndarray] = {}  # by first triangle
        sh = M.shutter_of(scene)
        vk, moving, movers, vbase, tbase = [], [], [], 0, 0
        ways = []  # each copy's over the shutter
        self._cp_mo = 0
        for me in scene.meshes:
            nv, nt = len(me.vertices), len(me.triangles)
            keys = M.vertex_keys(me.vertices, getattr(me, "vertices_prev", None), getattr(me, "vertices_next", None),
                                 sh)
            if keys is not None:
                rows = sum(len(k[0]) for k in vk)
                if getattr(me, "copies", None) is not None:
                    self._mo_copies[tbase] = keys[:, me.triangles]  # its copies share the swept boxes, in the mesh's own space
                    a["g_verts"][vbase:vbase + nv, 3] = rows + 1 + np.arange(nv)
                    vk.append(keys)
                else:
                    # what stands still is met as still things are (still: within the rounding of the numbers the card gets)
                    v = np.asarray(me.vertices, np.float64)
                    go = np.abs(keys - v).max((0, 2)) > 2.0**-22 * np.abs(v).max()
                    t = np.flatnonzero(go[me.triangles].any(1))
                    if len(t):
                        use = np.zeros(nv, bool)
                        use[me.triangles[t]] = True
                        a["g_verts"][vbase + np.flatnonzero(use), 3] = rows + 1 + np.arange(int(use.sum()))
                        vk.append(keys[:, use])
                        moving.append(tbase + t)
                        movers.append((me, tbase, t))
            if getattr(me, "copies", None) is not None and nt and len(me.copies):
                d = None if me.copy_move is None or sh <= 0.0 else sh * np.asarray(me.copy_move, np.float64).reshape(-1, 3)
                ways.append(np.zeros((len(me.copies), 3)) if d is None else d)
                if d is not None and np.abs(d).max() > 0.0:
                    A = np.asarray(me.copies, np.float64)[:, :, :3]
                    ok = np.abs(np.linalg.det(A)) > 1e-30
                    wide = 0.5 * (1.0 + abs(sh.position)) * np.abs(np.linalg.solve(A[ok], d[ok][:, :, None])).max(0).reshape(3) if ok.any() else np.zeros(3)
                    T = np.asarray(me.vertices, np.float64)[me.triangles][None] if keys is None else self._mo_copies[tbase]
                    self._mo_copies[tbase] = np.concatenate([T - wide, T + wide])  # one set of boxes holds every copy's way
                    self._cp_mo = 1
            vbase += nv
            tbase += nt
        if self._cp_mo:
            a["g_cp_v"] = np.pad(np.concatenate(ways), ((0, 0), (0, 1)), constant_values=0.5 - 0.5 * sh.position).astype(np.float32)
        if vk:
            # per moving vertex its KEYS positions in a row
            a["g_verts_mo"] = np.ascontiguousarray(
                np.concatenate([np.pad(k.transpose(1, 0, 2), ((0, 0), (0, 0), (0, 1))).reshape(-1, 4) for k in vk]),
                np.float32)
            self._mo_tris = np.concatenate([np.zeros(0, np.int64), *moving])
            self._mo_vkeys = np.concatenate([k.transpose(1, 0, 2) for k in vk])  # (moving verts, KEYS, 3)
            self._solids, own = M.solids(movers, sh) if self.solid_pieces else (None, np.zeros(0, np.int64))
            self._mo_all = self._mo_tris  # the still triangles leave all of them out
            if self._solids is not None:
                self._mo_tris = np.setdiff1d(self._mo_tris, own, assume_unique=True)
                a["g_so_tri"], a["g_so_m"] = self._solids.tris.astype(np.int32), self._solids.rows
            if len(self._mo_tris):
                a["g_mo_tri"] = self._mo_tris.astype(np.int32)
        self._verts_w = np.asarray(a["g_verts"])[:, 3].copy()
        # posed bodies: shell vertices between their keys (ShellMap.prev / next sheets), tet maps rebuilt from the rest
        # shell at the path's moment (field.slang tet_map)
        self._sh_keys: dict[int, np.ndarray] = {}
        sv_rows = []
        for k, shm in enumerate(getattr(self, "shells", [])):
            v0, now = self._sh_v0[k], self._sh_now[k]
            pv, nx = getattr(shm, "prev", None), getattr(shm, "next", None)
            keys = M.vertex_keys(now, None if pv is None else shm.shell_at(pv), None if nx is None else shm.shell_at(nx),
                                 sh)
            if keys is not None:
                row = sum(len(x) for x in sv_rows) // M.KEYS
                arrays["g_sv_x"][v0:v0 + len(now), 3] = row + 1 + np.arange(len(now))
                sv_rows.append(np.pad(keys.transpose(1, 0, 2), ((0, 0), (0, 0), (0, 1))).reshape(-1, 4))
                self._sh_keys[k] = keys
        if sv_rows:
            arrays["g_sv_mo"] = np.ascontiguousarray(np.concatenate(sv_rows), np.float32)
            rest = np.zeros((len(arrays["g_sv_x"]), 4), np.float32)
            for k, shm in enumerate(self.shells):
                rest[self._sh_v0[k]:self._sh_v0[k] + len(shm.rest_shell), :3] = shm.rest_shell
            arrays["g_sv_rest"] = rest

        sh = M.shutter_of(scene)
        self._inst_keys: dict[int, list] = {}
        rows = []
        for k, f in enumerate(scene.fields):
            if getattr(f, "shell", None) is not None:
                continue  # a posed body moves through its shell (not yet blurred)
            keys = M.transform_keys(f.matrix, f.matrix_prev, f.matrix_next, sh)
            if keys is None:
                continue
            self._inst_keys[k] = keys
            arrays["g_inst"][k]["fx"][2] = len(rows) + 1
            rows.append(M.keys_f4(keys))
        if rows:
            arrays["g_inst_mo"] = np.ascontiguousarray(np.concatenate(rows), np.float32)
        self._cam_keys = M.camera_keys(scene)

    def _strand_shutter(self, scene) -> float:
        from ..motion import shutter_of

        return shutter_of(scene)

    def _tet_boxes(self, k: int):
        keys = getattr(self, "_sh_keys", {}).get(k)
        if keys is None:
            return super()._tet_boxes(k)
        Y = keys[:, self.shells[k].tets]  # (KEYS, tets, 4, 3): the tet's vertices at every key
        Y = np.swapaxes(Y, 0, 1).reshape(len(self.shells[k].tets), -1, 3)
        pad = 1e-6 * float(np.ptp(keys.reshape(-1, 3), axis=0).max() or 1.0)
        return Y.min(1) - pad, Y.max(1) + pad

    has_lamp_fx = has_shares = False
    n_light_portals = 0

    def _lamp_fx(self, scene, a: dict) -> None:
        """What is on the lamps and in their way, and the openings that guide the world's light (lampfx.py)."""
        from .. import lampfx

        a["g_lx"], self.has_lamp_fx, n, self.has_shares = lampfx.table(scene, self._geo.lamp_of, len(scene.materials))
        self.n_light_portals = n if self.has_env_map and self.env_nee and not getattr(scene, "portals", None) else 0

    def _env_map(self, scene, a: dict, lamps) -> None:
        """The HDRI world (scene.EnvMap): texels bottom-up with their sampling density, the marginal and conditional
        CDFs (orrunrender.envmap.distribution), and NEE's chance of picking it: all of it without other lights, half
        with them (pbrt-v4's uniform light sampler between the map and the rest)."""
        em = getattr(scene, "env_map", None)
        from .. import envmap

        if em is None and getattr(scene, "light_portals", None) and not getattr(scene, "portals", None):
            em = envmap.of_world(scene)  # portals guide light samples of the world, which only a map has
        if em is None:
            return

        rows = np.ascontiguousarray(em.image[::-1], np.float32)
        h, w = rows.shape[:2]
        dens, marg, cond = envmap.distribution(em.image)
        tex = np.empty((h * w, 4), np.float32)
        tex[:, :3] = rows.reshape(-1, 3)
        tex[:, 3] = dens.reshape(-1)
        a["g_env_tex"], a["g_env_marg"], a["g_env_cond"] = tex, marg, cond.reshape(-1)
        rot = math.radians(em.rotation_deg)
        lamps["env_rot"] = (math.cos(rot), math.sin(rot), float(em.strength), 0.0)
        lamps["env_dim"] = (1, w, h, 0)
        others = self.n_lights > 0 or bool(lamps["sun_on"][0])
        lamps["p_env"] = (0.5 if others else 1.0) if self.env_nee else 0.0
        self.has_env_map = True

    has_env_map = False
    env_nee = True  # False: the HDRI is reached only by BSDF rays (a test reference for its light sampling)

    def _spectral(self, scene, a: dict, arrays: dict, sss: np.ndarray) -> None:
        """render.py's spectral uploads: reflectance and emitter spectra (sigmoid-polynomial coefficients), the
        subsurface radius spectra, tints, the sun and environment, the CIE tables and the field texels' spectra."""
        from .. import spectral as sp
        from ..field_layout import uplift_texels

        ms = scene.materials
        a["g_mat_refl"] = _f4(sp.uplift([m.albedo for m in ms]))
        espec = np.zeros((len(ms), 4), np.float32)
        info = a["g_mat_info"]
        for i, m in enumerate(ms):
            if not m.is_emissive:
                continue
            if m.blackbody_k > 0:
                info[i, 1] = 2
                espec[i] = (m.blackbody_k, 0.0, 0.0, max(m.emission) * sp.blackbody_norm(m.blackbody_k))
            else:
                c, k = sp.emitter_spectrum_params(m.emission)
                info[i, 1] = 1
                espec[i] = (*c[0], k[0] * sp.d65_norm())
        a["g_mat_espec"] = espec
        rc, rk = sp.radius_spectra(np.array([m.subsurface_radius for m in ms], np.float64))
        a["g_mat_sss_rc"] = np.concatenate([rc, rk[:, None]], 1).astype(np.float32)
        pms = [m.bsdf for m in ms if m.bsdf is not None]
        for name, key in (("g_p_spec", "specular_tint"), ("g_p_coat", "coat_tint"), ("g_p_sheen", "sheen_tint")):
            t = np.array([getattr(b, key) for b in pms] or [(1.0, 1.0, 1.0)], np.float64)
            a[name] = _f4(sp.uplift(t))
        lamps = a["g_lamps"]
        rgb = np.asarray(lamps["sun_rgb"][0][:3], np.float64)
        if lamps["sun_on"][0] and rgb.max() > 0:
            c, k = sp.emitter_spectrum_params(rgb)
            lamps["sun_kind"] = 1
            lamps["sun_spec"] = (*c[0], k[0] * sp.d65_norm())
        env = np.asarray(scene.environment, np.float64)
        if env.max() > 0:
            c, k = sp.emitter_spectrum_params(env)
            lamps["env_kind"] = 1
            a["g_env_spec"][0] = (*c[0], k[0] * sp.d65_norm())
        if lamps["env_dim"][0][0]:  # the HDRI: its RGB through the uplifted primaries times normalised D65
            lamps["env_rot"][0][3] = sp.d65_norm()
        sky = getattr(scene, "sky", None)
        if sky is not None:  # the gradient's three colours as emitter spectra (spectral.slang env_emit4)
            for row, rgb in enumerate((sky.zenith, sky.horizon, sky.ground), 1):
                if max(rgb) > 0:
                    c, k = sp.emitter_spectrum_params(np.asarray(rgb, np.float64))
                    a["g_env_spec"][row] = (*c[0], k[0] * sp.d65_norm())
            lamps["env_kind"] = 1
        _, cmf, d65 = sp.tables()
        a["g_cmf"] = _f4(cmf)
        a["g_d65"] = np.asarray(d65, np.float32)
        col = arrays["g_tex_col"].view(np.uint8).reshape(-1, 4)[:, :3]
        a["g_tex_coef"] = _f4(uplift_texels(col)) if len(col) else np.zeros((1, 4), np.float32)
        basis = sp.uplift(np.eye(3))
        lam = sp.tables()[0]
        minv = np.linalg.inv(sp.reflectance_to_srgb(sp.sigmoid_poly(basis, lam)).T)
        g = np.zeros((6, 4), np.float32)
        g[:3, :3], g[3:, :3] = basis, minv
        g[0, 3] = sp.d65_norm()  # rgb_emit4 (emission tiles)
        a["g_sp"] = g

    def _fields_fr6(self, scene, a: dict, stores: dict, us: float) -> None:
        """FR6 field data: float tile channels (skin, recipe), relief bounds and singular points, hero instances and
        the coarser levels their point reads need."""
        from .. import field as F
        from .. import field_layout as G
        from .. import field_tiles as FT
        from .. import recipe as recipe_mod

        mm_unit = 1.0e-3 / us
        order = sorted(stores.items(), key=lambda kv: kv[1])  # (id(bs), store index) in store order
        by_id = {id(f.bricks): f.bricks for f in scene.fields}
        f3, ph = [], []
        n3 = nph = 0
        st_r, st_t0, dh_all, sg_all, st_sg = {}, {}, [], [], {}
        cr_b_all, cr_idx_all, cr_seg_all, cr_n = [], [], [], [0, 0]
        for key, si in order:
            bs = by_id[key]
            lv = bs.levels[0]
            c = bs.cell_at(0)
            has_tiles = lv.facing is not None and lv.ntiles > 0
            rs, t0s = [], []
            for name in G.FCHANNELS:
                ch = bs.channels.get(name)
                if not has_tiles or ch is None or name not in lv.tiles:
                    rs.append(0)
                    t0s.append(0)
                    continue
                if ch.encoding != FT.SHADED[name]:
                    raise ValueError(f"tile channel {name} must be {FT.SHADED[name]}, not {ch.encoding}")
                vals = FT.texels(bs, name, 0).astype(np.float64)
                if ch.encoding == "recipe":
                    k = len(ch.scale)
                    vals = vals[..., :k] * np.asarray(ch.scale) + np.asarray(ch.offset)
                vals = vals.reshape(-1, vals.shape[-1])
                rs.append(ch.r)
                if name == "ridge_phase":
                    t0s.append(nph)
                    ph.append(vals[:, 0])
                    nph += len(vals)
                else:
                    t0s.append(n3)
                    pad = np.zeros((len(vals), 3))
                    pad[:, :min(vals.shape[1], 3)] = vals[:, :3]
                    f3.append(pad.astype(np.float16))  # as it is uploaded: these are most of the memory
                    n3 += len(vals)
                    if self.room and ch.r > QUICK_R and name not in G.RECIPE_CH and name not in ("skin_epi", "skin_derm"):
                        self._room_at.setdefault(si, {})[name] = n3
                        f3.append(np.zeros((lv.ntiles * QUICK_R**2, 3), np.float16))
                        n3 += len(f3[-1])
            st_r[si] = rs + [0] * (NF - len(rs))
            st_t0[si] = t0s + [0] * (NF - len(t0s))
            self._tile_at[si].update({c: (rs[k], t0s[k]) for k, c in enumerate(G.FCHANNELS) if rs[k]})  # retile()
            hb, lb = recipe_mod.bounds(bs, mm_unit)
            dh_all.append(np.stack([hb * mm_unit / c, lb], 1).astype(np.float32))
            cf, cc, ci, (ca, cb, cd, cw) = recipe_mod.crease_lists(bs, mm_unit)  # C2 creases, as FieldUpload
            cr_b_all.append(np.stack([cf + cr_n[1], cc], 1).astype(np.int32))
            cr_idx_all.append(ci + cr_n[0])
            cr_seg_all.append(np.concatenate([ca, cb, cd, cw], 1))
            cr_n[0] += len(ca)
            cr_n[1] += len(ci)
            sing = getattr(bs, "recipe_singular", None)
            sing = np.zeros((0, 7)) if sing is None else np.asarray(sing, np.float64).reshape(-1, 7)
            st_sg[si] = (len(sg_all), len(sing))
            sg_all.extend(sing.tolist())
        if scene.fields:
            fr = np.array([st_r[stores[id(f.bricks)]] for f in scene.fields], np.int32)
            ft = np.array([st_t0[stores[id(f.bricks)]] for f in scene.fields], np.int32)
            a["g_f_r"], a["g_f_t0"] = fr.ravel(), ft.ravel()
            self._fr6 = fr.copy(), ft.copy()
            a["g_inst_sg"] = np.array([st_sg[stores[id(f.bricks)]] for f in scene.fields], np.int32)
            for f in scene.fields:
                if f.bricks.channels.keys() & set(G.RECIPE_CH):
                    sv = np.linalg.svd(np.asarray(f.matrix, np.float64)[:3, :3], compute_uv=False)
                    if np.abs(sv - 1.0).max() > 1e-6:
                        raise ValueError(f"field {f.name}: a store with detail-recipe tiles (millimetre relief) must be "
                                         "placed unscaled")
        if f3:
            a["g_tex_f3"] = np.concatenate(f3).astype(np.float16).ravel()
        if ph:
            a["g_tex_ph"] = np.concatenate(ph).astype(np.float32)
        if dh_all:
            a["g_b_dh"] = np.concatenate(dh_all)
            a["g_b_cr"] = np.concatenate(cr_b_all).reshape(-1, 2)
            if cr_n[1]:
                seg = np.concatenate(cr_seg_all)
                a["g_cr_idx"] = np.concatenate(cr_idx_all).astype(np.int32)
                a["g_cr_a"], a["g_cr_b"] = _f4(seg[:, 0:3]), _f4(seg[:, 3:6])
                a["g_cr_dw"] = seg[:, 6:10].astype(np.float32)
        self.displaced = bool(dh_all and np.concatenate(dh_all)[:, 0].max() > 0)
        if sg_all:
            sg = np.array(sg_all, np.float64).reshape(-1, 7)
            nrm = sg[:, 3:6] / np.maximum(np.linalg.norm(sg[:, 3:6], axis=1, keepdims=True), 1e-30)
            a["g_sg_p"] = np.concatenate([sg[:, :3], sg[:, 6:7]], 1).astype(np.float32)
            a["g_sg_n"] = _f4(nrm)
        # hero instances
        heroes = [i for i, f in enumerate(scene.fields) if int(getattr(f, "priority", 0)) > 0]
        self.n_hero = len(heroes)
        if not scene.fields:
            return
        if len(heroes) > G.MAX_HEROES:
            raise ValueError(f"{len(heroes)} hero instances; the renderer blends at most {G.MAX_HEROES}")
        hero = np.zeros(len(scene.fields), HERO_DT)
        inv, lo_c, hi_c = [], [], []
        for i, f in enumerate(scene.fields):
            bs = f.bricks
            m = np.eye(4)
            m[:3, :] = f.matrix
            inv.append(np.linalg.inv(m))
            pri = int(getattr(f, "priority", 0))
            cov = np.asarray(f.cover if pri > 0 else np.zeros(6), np.float64).reshape(6)
            lo_c.append(cov[:3])
            hi_c.append(cov[3:])
            sv = np.linalg.svd(m[:3, :3], compute_uv=False)
            lv = bs.levels[0]
            c = bs.cell_at(0)
            blo = bs.origin + lv.coord * (F.BRICK * c)
            slo, shi = blo.min(0), (blo + F.BRICK * c).max(0)
            if pri > 0:
                slo, shi = np.minimum(slo, cov[:3]), np.maximum(shi, cov[3:])
            corners = np.array([[x, y, z] for x in (slo[0], shi[0]) for y in (slo[1], shi[1]) for z in (slo[2], shi[2])])
            cw = corners @ m[:3, :3].T + m[:3, 3]
            hero[i]["clo"] = (*cov[:3], float(f.band) if pri > 0 else 0.0)
            hero[i]["chi"] = (*cov[3:], float(sv[-1]))
            hero[i]["org"] = (*np.asarray(bs.origin, np.float64), c)
            hero[i]["wlo"] = (*cw.min(0), 0.0)
            hero[i]["whi"] = (*cw.max(0), 0.0)
            hero[i]["priority"] = pri
        for x in range(len(heroes)):
            for y in range(x + 1, len(heroes)):
                if G._covers_overlap(inv, lo_c, hi_c, heroes[x], heroes[y]):
                    raise ValueError("hero instances' cover boxes overlap; the renderer blends one hero at a point")
        a["g_hero"] = hero
        if heroes:
            a["g_heroes"] = np.array(heroes, np.int32)
            self._coarse(scene, a, stores, by_id, order)

    def _coarse(self, scene, a, stores, by_id, order) -> None:
        """Every store's coarser levels (1 .. top) for the hero band's point reads, under the page table's rows."""
        slv = np.zeros(max(len(order), 1), STORELV_DT)
        aprs = []
        rows = 0
        for key, si in order:
            bs = by_id[key]
            nlv = len(bs.levels)
            cl = np.zeros(8, np.int32)
            for lvn in range(1, min(nlv, 9)):
                lv = bs.levels[lvn]
                c = bs.cell_at(lvn)
                ap = bs.apron(lvn)
                aprs.append((np.ascontiguousarray(ap.transpose(0, 3, 2, 1)).reshape(len(lv), -1) / c).astype(np.float16))
                cl[lvn - 1] = rows
                rows += len(lv)
            slv[si]["cl0"], slv[si]["cl1"] = cl[:4], cl[4:]
            slv[si]["info"] = (float(bs.band), float(nlv - 1), float(getattr(bs, "top", nlv - 1)), 0.0)
            top_box = getattr(bs, "top_box", None)
            if top_box is not None and getattr(bs, "top", nlv - 1) == nlv - 1:
                lo = np.asarray(top_box[0], np.int64) * 8
                slv[si]["t0"] = (*lo, 1)
                slv[si]["t1"] = (*(lo + np.asarray(top_box[1], np.int64) * 8 - 1), 0)
        a["g_store_lv"] = slv
        if aprs:
            a["g_cl_apron"] = np.concatenate(aprs).ravel()

    def _volume(self, scene, a: dict, us: float) -> None:
        from .. import volume as volume_mod

        vols = getattr(scene, "volumes", [])
        self.has_vol = bool(vols)
        self.vol_white = any(getattr(v, "look", "") in volume_mod.WHITE_LOOKS for v in vols)  # (absorbs nothing)
        if not vols:
            return
        t_open, _, t_close = shutter_of(scene).moments()
        longest = max(abs(t_open), abs(t_close)) if self.has_motion else 0.0
        ts = [t for t in (volume_mod.upload(x, us, longest) for x in vols) if t.n]
        self.vol_moves = any(t.vel is not None for t in ts)
        self.vol_count, self.vol_glow = max(len(ts), 1), any(t.glow is not None for t in ts)
        v = np.zeros(max(len(ts), 1), VOL_DT)
        fx = np.zeros((4 * len(v), 4), np.float32)
        cells = rows = 0
        self.vol_tint = any(t.rgb is not None for t in ts)
        parts: dict[str, list] = {k: [] for k in ("leaf", "maj", "dens", "temp", "flame", "glow")}
        for i, t in enumerate(ts):
            n = len(t.dens)
            parts["leaf"].append(np.where(t.leaf >= 0, t.leaf + rows, -1).astype(np.int32))
            for k in ("maj", "dens"):
                parts[k].append(getattr(t, k).astype(np.float32))
            for k, on in (("temp", t.has_t), ("flame", t.has_f), ("glow", t.glow is not None)):
                parts[k].append(getattr(t, k).astype(np.float32) if on else np.zeros(n, np.float32))
            fx[4 * i:4 * i + 4] = ((*t.glow_colour, t.glow_strength), (*t.glow_colour2, 0.0), (cells, t_open, t_close - t_open, float(t.vel is not None)), (float(t.rgb is not None), t.deep, 0.0, 0.0))
            cells += len(t.leaf)
            rows += n // 512
            if cells > 1 << 24:
                raise ValueError("the scene's volumes are too large together")
            v[i]["org"] = (*t.org, t.inv_vs)
            v[i]["lo"] = (*t.lo, 1)
            v[i]["dim"] = (*t.dim, int(t.has_t) | (int(t.has_f) << 1) | (t.soot << 2))
            v[i]["col"] = (*t.col, t.g)
            v[i]["kab"] = (*t.kab, t.bb)
            v[i]["col_c"] = (*t.col_c, t.dscale)
            v[i]["sac_c"] = (*t.sac_c, t.t_scale)
            v[i]["tint"] = (*t.tint, t.t_off)
            v[i]["tint_c"] = (*t.tint_c, t.escale)
        if ts:
            for k, p in parts.items():
                if any(np.any(x) for x in p) or k in ("leaf", "maj", "dens"):
                    a[f"g_vol_{k}"] = np.concatenate(p)
                else:
                    a[f"g_vol_{k}"] = np.zeros(1, np.float32)
            a["g_bb_tab"] = np.asarray(ts[0].bb_tab, np.float32).reshape(-1, 4)
            if self.vol_tint:
                a["g_vol_rgb"] = np.concatenate([t.rgb if t.rgb is not None else np.zeros((2 * len(t.dens), 4), np.float32) for t in ts])
            if self.vol_moves:
                a["g_vol_vel"] = np.concatenate([_half3(t.vel) if t.vel is not None else np.zeros((len(t.dens) // 8, 2), np.uint32)
                                                 for t in ts])
            self._volume_lights(ts, a)
        a["g_vol"], a["g_vol_fx"] = v, fx

    def _volume_lights(self, ts: list, a: dict) -> None:
        """The leaves of glowing gas that light samples pick (volume.slang vol_light)."""
        power = np.concatenate([t.power for t in ts])
        total = float(power.sum())
        self.vol_light = bool(self.gas_light and total > 0.0 and np.isfinite(total))
        if not self.vol_light:
            return
        lit = np.nonzero(power > 0.0)[0]
        chance = power[lit] / total
        first = np.cumsum([0, *(len(t.power) for t in ts)])
        vol = np.searchsorted(first, lit, side="right") - 1
        a["g_vol_li"] = np.concatenate([[[len(lit), 0]], np.stack([vol, lit - first[vol]], 1)]).astype(np.int32)
        a["g_vol_lc"] = np.concatenate([[0.0], np.cumsum(chance)]).astype(np.float32)
        a["g_vol_lc"][-1] = 1.0
        lp = np.zeros(len(power), np.float32)
        lp[lit] = chance * (np.array([t.inv_vs for t in ts])[vol] / 8.0) ** 3
        a["g_vol_lp"] = lp

    # surfaces find glowing gas with light samples (off: by their own rays alone, the slow reference)
    gas_light = os.environ.get("ORRUNRENDER_GAS_LIGHT", "1") != "0"

    def _hole(self, scene, a: dict) -> None:
        from .. import volume as volume_mod

        hole, stars = getattr(scene, "hole", None), getattr(scene, "stars", None)
        self.has_hole, self.has_stars = hole is not None, stars is not None and stars.brightness > 0.0
        if self.has_hole:
            group = self.light_groups.index(hole.lightgroup) if hole.lightgroup in self.light_groups else -1
            a["g_hole"] = hole.rows(group)
            a["g_bb_tab"] = volume_mod.bb_table()
        if self.has_stars:
            a["g_stars"] = stars.rows()
        self.has_night = scene.night is not None
        if self.has_night:
            a.update(night.arrays(scene.night))
        portals = list(getattr(scene, "portals", ()) or ())
        self.has_portals = bool(portals)
        if portals:
            from ..portal import MAX_PORTALS, rows

            if len(portals) > MAX_PORTALS:
                raise ValueError(f"at most {MAX_PORTALS} portals in a scene; this one has {len(portals)}")
            a["g_portal"] = rows(portals)

    def _glow(self, scene, a: dict) -> None:
        """Particles, curves and energy surfaces (glow.py)."""
        glows = [g for g in getattr(scene, "glows", []) if len(g)]
        energy = [e for e in getattr(scene, "energy", []) if len(e.triangles)]
        self.has_glow, self.has_energy = bool(glows), bool(energy)
        group = {g: i for i, g in enumerate(self.light_groups)}
        if glows:
            from ..motion import shutter_of

            sh = shutter_of(scene)
            mid = np.float32(sh.moments()[1])

            def rows(xyz, w) -> np.ndarray:
                out = np.empty((sum(map(len, glows)), 4), np.float32)
                np.concatenate([xyz(g) for g in glows], out=out[:, :3])
                out[:, 3] = np.concatenate([np.broadcast_to(np.float32(w(g)), len(g)) for g in glows])
                return out

            a["g_gl_a"] = rows(lambda g: g.a + g.va * mid if mid else g.a, lambda g: g.ra)
            a["g_gl_b"] = rows(lambda g: g.b + g.vb * mid if mid else g.b, lambda g: g.rb)
            a["g_gl_va"] = rows(lambda g: g.va * np.float32(sh), lambda g: 0.0)
            a["g_gl_vb"] = rows(lambda g: g.vb * np.float32(sh), lambda g: 0.0)
            a["g_gl_c"] = rows(lambda g: g.colour, lambda g: self._geo.glow_material)
            a["g_gl_e"] = rows(lambda g: g.emission, lambda g: group.get(g.lightgroup, -1))
        if energy:
            tri, hits, sheets, v0, h0 = [], [], [], 0, 0
            for k, e in enumerate(energy):
                tri.append(np.concatenate([e.triangles + v0, np.full((len(e.triangles), 1), k)], 1))
                sheets.append(e.rows(group.get(e.lightgroup, -1), h0))
                hits.append(np.concatenate([e.hits, np.zeros((len(e.hits), 2), np.float32)], 1).reshape(-1, 4))
                v0 += len(e.vertices)
                h0 += len(e.hits)
            a["g_en_tri"] = np.concatenate(tri).astype(np.int32)
            a["g_en_v"] = np.concatenate([np.column_stack([e.vertices, e.level]) for e in energy]).astype(np.float32)
            tint = np.concatenate([e.packed_tint() for e in energy])
            a["g_en_n"] = np.column_stack([np.concatenate([e.normals for e in energy]), tint[:, 0]]).astype(np.float32)
            a["g_en_p"] = np.column_stack([np.concatenate([e.rest for e in energy]), tint[:, 1]]).astype(np.float32)
            a["g_en_s"] = np.concatenate(sheets)
            if h0:
                a["g_en_hit"] = np.concatenate(hits).astype(np.float32)

    def _wet(self, scene, a: dict) -> None:
        w = getattr(scene, "wet", None)
        self.has_wet = w is not None and (float(np.max(w.wet)) > 0.0 or w.outside > 0.0)
        if self.has_wet:
            h = np.asarray(w.height, np.float32)
            a["g_wet"] = np.stack([h, np.asarray(w.wet, np.float32)], -1).reshape(-1, 2)
            a["g_wet_info"] = np.array([[*w.lo_xy, 1.0 / w.cell, w.outside], [h.shape[1], h.shape[0], w.cell, 0.0],
                                         [w.time, w.rain, 0.0, 0.0]],
                                       np.float32)

    # -- acceleration structures ------------------------------------------------------------------------------------
    def _accel(self, scene, st_boxes, stores, mats, lv_boxes) -> None:  # film: level 0 only (no FR5 LOD)
        dev = self.dev
        blases, inst_blas, inst_m, masks = [], [], [], []
        for lo, hi in st_boxes:
            b, buf = _aabb_blas(dev, lo, hi)
            blases.append(b)
            self.keep.append(buf)
        from .. import motion as M

        for k, (f, m) in enumerate(zip(scene.fields, mats)):
            keys = self._inst_keys.get(k)
            if keys is not None:  # motion blur: the world boxes its bricks sweep over the shutter (res.slang inst_ray)
                lo, hi = st_boxes[stores[id(f.bricks)]]
                b, buf = _aabb_blas(dev, *M.swept_boxes(lo, hi, keys))
                self.keep += [b, buf]
                inst_blas.append(b)
                inst_m.append(np.eye(4)[:3, :])
            else:
                inst_blas.append(blases[stores[id(f.bricks)]])
                inst_m.append(m)
            if getattr(f, "shell", None) is not None:  # FR9: rest world, reached through the shell's posed tets
                masks.append(SHELL_MASK)
            else:
                masks.append(HERO_MASK if int(getattr(f, "priority", 0)) > 0 else SCENE_MASK)
        verts, tris = self._tri
        eye = np.eye(4)[:3, :]
        mo = getattr(self, "_mo_tris", np.zeros(0, np.int64))
        gone = getattr(self, "_mo_all", mo)
        if len(gone):  # moving triangles stay in the static BLAS collapsed to a point (primitive indices keep)
            tris = tris.copy()
            tris[gone] = tris[gone][:, :1]
        self._flags["g_cp_first"] = len(inst_blas)
        self._flags["g_cp_mo"] = getattr(self, "_cp_mo", 0)
        for first, end, copies in self._tri_runs:
            swept = None if copies is None else getattr(self, "_mo_copies", {}).get(first)
            if swept is not None:  # copies of a moving mesh: its triangles' swept boxes at each copy's place
                b, buf = _aabb_blas(dev, *_swept_tris(swept))
                bufs = [buf]
            else:
                b, bufs = _tri_blas(dev, verts, tris[first:end])
            n = 1 if copies is None else len(copies)
            inst_blas += [b] * n
            inst_m += [eye] if copies is None else [np.asarray(copies)]
            masks += [SCENE_MASK if swept is None else MOTRI_MASK] * n
            self.keep += [b] + bufs
        if self.lamp_base < self.proxy_base:
            b, bufs = _tri_blas(dev, verts, tris[self.lamp_base:self.proxy_base])
            inst_blas.append(b)
            inst_m.append(eye)
            masks.append(LAMP_MASK)
            self.keep += [b] + bufs
        self._flags["g_mo_inst"] = -1
        if len(mo):  # their swept boxes, under MOTRI_MASK (scene.slang scene_query meets them at the path's moment)
            vt = np.zeros((len(verts), M.KEYS, 3))
            vt[:] = np.asarray(verts)[:, None, :]
            moving_v = np.nonzero(self._verts_w > 0)[0]
            vt[moving_v] = self._mo_vkeys[(self._verts_w[moving_v] - 1).astype(np.int64)]
            corners = vt[self._tri[1][mo]]  # (n, 3 verts, KEYS, 3)
            b, buf = _aabb_blas(dev, *_swept_tris(corners.transpose(2, 0, 1, 3)))
            self._flags["g_mo_inst"] = len(inst_blas)
            inst_blas.append(b)
            inst_m.append(eye)
            masks.append(MOTRI_MASK)
            self.keep += [b, buf]
        self._flags["g_so_inst"] = -1
        so = getattr(self, "_solids", None)
        if so is not None:  # solid pieces: a box each, and their triangles in cells of their own that only solid_hit looks at
            b, buf = _aabb_blas(dev, so.lo, so.hi)
            self._flags["g_so_inst"] = len(inst_blas)
            c, bufs = _tri_blas(dev, so.rest.reshape(-1, 3), np.arange(3 * len(so.tris)).reshape(-1, 3))
            inst_blas += [b, c]
            inst_m += [eye, eye]
            masks += [MOTRI_MASK, SOLID_MASK]
            self.keep += [b, buf, c, *bufs]
        if not inst_blas:  # nothing at all: a box far away keeps the TLAS valid
            b, buf = _aabb_blas(dev, np.full((1, 3), 1e6, np.float32), np.full((1, 3), 1e6 + 1, np.float32))
            inst_blas.append(b)
            inst_m.append(eye)
            masks.append(0x80)
            self.keep += [b, buf]
        inst_m = np.concatenate([np.asarray(m, np.float32).reshape(-1, 3, 4) for m in inst_m])  # (copies by the million)
        self.tlas, il = _tlas(dev, inst_blas, inst_m, masks)
        self.blases = blases
        self.keep += blases + [il]

    # -- the program and the frame ----------------------------------------------------------------------------------
    def features(self) -> dict[str, int]:
        return {"FEAT_SSS": int(self.has_sss), "FEAT_PASSES": int(bool(self.use_passes)), "FEAT_MAT": int(self.has_mat),
                "FEAT_LAMPS": int(self.has_lamps), "FEAT_VOL": int(self.has_vol), "FEAT_SPEC": int(self.spectral),
                "FEAT_HAIR": int(self.n_pieces > 0), "FEAT_WET": int(getattr(self, "has_wet", False)),
                "FEAT_HOLE": int(getattr(self, "has_hole", False)), "FEAT_STARS": int(getattr(self, "has_stars", False)),
                "FEAT_NIGHT": int(getattr(self, "has_night", False)),
                "FEAT_GLOW": int(getattr(self, "has_glow", False)), "FEAT_ENERGY": int(getattr(self, "has_energy", False)),
                "FEAT_PORTAL": int(getattr(self, "has_portals", False)),
                "FEAT_VIS": int(self.has_vis or self.has_catcher), "FEAT_SHOWN": int(self.has_shown), "FEAT_ALPHA": int(self.has_alpha),
                "FEAT_CTL": int(self.has_ctl), "FEAT_LINE": int(self.has_lines),
                "FEAT_SKIN": int(getattr(self, "has_skin", True) or self.force_skin_code),
                "VOL_EQUI": int(bool(self.has_vol and self.vol_equiangular))}

    force_skin_code = False  # compile the layered-skin code in even when no material uses it (A/B timing)

    # Subsurface walk steps march the skin relief's ridges and creases only, coarser (film.slang); "exact" marches all
    # of it as camera rays do (the Warp reference's way, 1.4x slower on the grown fingertip).
    walk_relief = os.environ.get("ORRUNRENDER_WALK_RELIEF", "fast")

    def _main_kernel(self) -> tuple:
        prog = self._program()
        # film v2: a film program built for the ray-tracing pipeline only (_rg) has no compute kernel
        return prog, None if self._rg is not None else \
            kept_pipeline(self.dev, prog, "compute", lambda: self.dev.create_compute_kernel(prog))

    def _program(self):
        feats = self.features()
        if self.walk_relief == "exact":
            feats.update(RELIEF_LOD_RAYS=0, RELIEF_WALK_STEPS=64, RELIEF_WALK_BISECT=16)
        name = "film_" + "".join(str(v) for v in feats.values())
        src = "".join(f"#define {k} {v}\n" for k, v in feats.items())
        if feats["FEAT_HAIR"] and feats["FEAT_SPEC"]:  # melanin absorption at the hero wavelengths (hair.py power laws)
            from .. import hair as H

            src += "".join(f"#define {k} {float(v)!r}\n" for k, v in zip(
                ("HAIR_EU_A", "HAIR_EU_K", "HAIR_PH_A", "HAIR_PH_K"), (*H.EU_LAW, *H.PHEO_LAW), strict=True))
        if not self.walk_loop:
            src += "#define FILM_WALK_LOOP 0\n"
            name += "_w0"
        if self.film_stats:
            src += f"#define FILM_STATS {int(self.film_stats)}\n"
            name += f"_st{int(self.film_stats)}"
        if self.lamb_nee > 1:
            src += f"#define LAMB_NEE {int(self.lamb_nee)}\n"
            name += f"_ln{int(self.lamb_nee)}"
        if (int(self.rr_start), bool(self.rr_sqrt)) != (3, False):
            src += f"#define FILM_RR_START {int(self.rr_start)}\n#define FILM_RR_SQRT {int(bool(self.rr_sqrt))}\n"
            name += f"_rr{int(self.rr_start)}{int(bool(self.rr_sqrt))}"
        if self.sharp_pdf != 10.0:
            src += f"#define SHARP_PDF {float(self.sharp_pdf)!r}\n"
            name += f"_sh{float(self.sharp_pdf)!r}"
        if self.portal_share is not None:
            src += f"#define PORTAL_SHARE {float(self.portal_share)!r}\n"
            name += f"_ps{float(self.portal_share)!r}"
        if getattr(self, "vol_white", False):
            src += "#define FILM_VOL_RR 0\n"
            name += "_vw"
        film = '#include "film.slang"\n'
        if getattr(self, "graph_name", ""):
            head, _, code = self.graph_code.partition("//@@\n")
            name, src, film = f"{name}_{self.graph_name}", src + head, film + code
        mod = self.dev.load_module_from_source(name, src + film)
        self._rg = None
        rt = self.film_rt
        if rt is None:
            rt = 0 if is_cpu_adapter(self.dev.info.adapter_name, 0) else 1
        if rt and spy.Feature.ray_tracing in self.dev.features:
            # film v2: the kernel through the ray-tracing pipeline (film_rg; 2 = with Shader Execution Reordering)
            rmod = mod if rt == 1 else self.dev.load_module_from_source(
                name + f"_ser{rt - 1}", src + f"#define FILM_SER {rt - 1}\n" + film)
            rprog = self.link([rmod], ["film_rg"])
            rec = int(self.rt_recursion)
            self._rg = kept_pipeline(self.dev, rprog, f"rt{rec}", lambda: (
                self.dev.create_ray_tracing_pipeline(program=rprog, hit_groups=[], max_recursion=rec,
                                                     max_ray_payload_size=16),
                self.dev.create_shader_table(program=rprog, ray_gen_entry_points=["film_rg"])))
            return rprog  # no compute kernel: half the compile time (every render goes through the RT pipeline)
        return self.link([mod], ["film_main"])

    # Film v2 R0 (2026-12-20, MoonHome 4080, tools/slang/film_v2_profile.py): the film kernel run as a ray-generation
    # shader is 1.6-2.1x the same kernel in compute (head 43 -> 83-92 spp/s, body 65 -> 113), picture bit-identical,
    # and faster than every compute wavefront tried (state in buffers, separate walk / shadow / ray kernels): the
    # default on GPUs with RT pipelines. 0 = compute, 2 = + SER (3-4x slower). None: lavapipe, which has RT pipelines
    # too but takes about twice as long to compile one (minutes, on one core) and gains nothing, gets compute.
    film_rt = int(os.environ["ORRUNRENDER_FILM_RT"]) if os.environ.get("ORRUNRENDER_FILM_RT") else None
    rt_recursion = int(os.environ.get("ORRUNRENDER_RT_RECURSION", "1"))  # the raygen traces inline only
    # Render settings (Cycles' Light Paths > Clamping): the largest light one sample adds at its first hit (direct)
    # and after it (indirect); 0 = no limit. Clamping trades a little energy for fewer fireflies.
    clamp_direct = 0.0
    clamp_indirect = 0.0
    # Light samples at a diffuse vertex (a skin walk's exit, a Lambert surface), MIS-weighted by count: shadow rays
    # are cheap next to the ~16-step walk that found the exit
    # (gate run 50621516400: 2 samples = 1.09-1.23x at equal error, 4 = 1.07-1.21x; unbiased, the reference unchanged)
    lamb_nee = int(os.environ.get("ORRUNRENDER_LAMB_NEE", "2"))
    # Path Russian roulette (film.slang roulette): from this bounce on; rr_sqrt = Cycles' sqrt(throughput) chance
    rr_start = 3
    rr_sqrt = False
    # scenes with a black hole, stars or glowing things: a surface sampled more sharply than this finds light by its own
    # rays only (film.slang SHARP_SPLIT). -1: every surface does, a slow reference without stand-ins for what glows
    sharp_pdf = 10.0
    portal_share: float | None = None  # light samples that look through portals (0: only paths do: slow, for tests)
    film_stats = 0  # count rays a pixel (FILM_STATS, film_v2_profile.py): ray_stats() after a render
    def ray_stats(self) -> dict:
        """Mean rays a sample (walk steps, path rays, shadow rays) and walks a sample, over the frame (stats=True)."""
        g = self.bufs["g_half"].to_numpy().view(np.float32).reshape(-1, 4).astype(np.float64)
        n = max(self.samples, 1) * g.shape[0]
        t = g.sum(0) / n
        if int(self.film_stats) == 3:  # clock time shares by path state (the last state of each sample left out)
            tot = max(t.sum(), 1e-9)
            return {"t_path_hits": round(t[0] / tot, 3), "t_shadow": round(t[1] / tot, 3),
                    "t_walks": round(t[2] / tot, 3), "t_entry_diffuse": round(t[3] / tot, 3)}
        if int(self.film_stats) == 2:  # clock time shares of the whole pixel's
            tot = max(t[3], 1e-9)
            return {"t_walk": round(t[0] / tot, 3), "t_path_rays": round(t[1] / tot, 3),
                    "t_shadow_rays": round(t[2] / tot, 3), "t_rest": round(1.0 - t[:3].sum() / tot, 3)}
        return {"walk_steps": round(t[0], 3), "path_rays": round(t[1], 3), "shadow_rays": round(t[2], 3),
                "walks": round(t[3], 4), "steps_per_walk": round(t[0] / max(t[3], 1e-9), 2)}

    # Lamps in fog by equiangular sampling along each segment (film.slang VOL_EQUI; ORRUNRENDER_VOL_EQUI=0 turns it off:
    # lamp light then comes only at delta tracking's scatter events, sparkly in thin beams). Only volume scenes compile it.
    vol_equiangular = os.environ.get("ORRUNRENDER_VOL_EQUI", "1") != "0"

    walk_loop = os.environ.get("ORRUNRENDER_WALK_LOOP", "1") != "0"  # walk steps in a tight loop (film.slang)

    # -- link-time switches: scene.slang's SCENE_HAIR / SCENE_SHELLS for every program over the film scene -----------
    def scene_constants(self):
        """The module exporting scene.slang's switches, or None for a scene with neither hair nor posed bodies."""
        hair, shells = self.n_pieces > 0, bool(self.shells)
        fields = shells or len(self.scene.fields) > 0 or not self.mesh_only
        lobes = -1 if fields else self.prin_lobes()  # field tiles can paint metal, anisotropy, coat: keep every lobe
        sph = bool(self.light_spherical)
        vols, glow = int(getattr(self, "vol_count", 1)), bool(getattr(self, "vol_glow", False))
        tint = bool(getattr(self, "vol_tint", False))
        # (rays bend near a black hole and jump at a portal: there a light sample and a ray don't mean the same way)
        gas = bool(getattr(self, "vol_light", False)) and not getattr(self, "has_hole", False) and not getattr(self, "has_portals", False)
        blur = bool(getattr(self, "_mo_copies", None))  # (mesh copies that move over the shutter)
        solid = getattr(self, "_solids", None) is not None
        fx, ways = bool(getattr(self, "has_lamp_fx", False)), int(getattr(self, "n_light_portals", 0))
        flows = bool(getattr(self, "vol_moves", False))
        if not (fx or ways or flows or hair or shells or sph or vols > 1 or glow or tint or gas or blur or solid) and fields:
            return None
        b = {True: "true", False: "false"}
        return self.dev.load_module_from_source(
            f"film_scene_{int(hair)}{int(shells)}{int(fields)}{int(sph)}_{lobes & 0xFFFF}_{vols}{int(glow)}{int(tint)}{int(gas)}{int(blur)}{int(solid)}"
            + (f"_x{int(fx)}{ways}{int(flows)}" if fx or ways or flows else ""),
            f"export static const bool SCENE_HAIR = {b[hair]};\nexport static const bool SCENE_SHELLS = {b[shells]};\n"
            f"export static const bool SCENE_FIELDS = {b[fields]};\nexport static const int PRIN_LOBES = {lobes};\n"
            f"export static const bool LIGHT_SPHERICAL = {b[sph]};\n"
            f"export static const int VOL_COUNT = {vols};\nexport static const bool VOL_GLOW = {b[glow]};\n"
            f"export static const bool VOL_TINT = {b[tint]};\nexport static const bool VOL_LIGHT = {b[gas]};\n"
            f"export static const bool COPY_BLUR = {b[blur]};\nexport static const bool SOLID_BLUR = {b[solid]};\n"
            + (f"export static const bool LAMP_FX = {b[fx]};\nexport static const int LIGHT_PORTALS = {ways};\n"
               f"export static const bool VOL_MOVES = {b[flows]};\n" if fx or ways or flows else ""))

    # Sample lamp triangles by solid angle (lights.slang LIGHT_SPHERICAL; ORRUNRENDER_LIGHT_SPHERICAL=1). Off: on the
    # 4090 gate (50630213535) it cut the noise a sample by only 1-2% and cost 6-16% speed with studio lamps.
    light_spherical = os.environ.get("ORRUNRENDER_LIGHT_SPHERICAL", "0") == "1"

    def prin_lobes(self) -> int:
        """principled.slang's PRIN_LOBES bits for the lobes some material of the scene has (the rest compile out)."""
        pm = getattr(self, "pmats", None)
        if pm is None:
            return -1
        used = {1: pm["metallic"], 2: pm["transmission"], 4: pm["coat_w"], 8: pm["sheen_w"], 16: pm["tf_w"],
                32: np.maximum(pm["aniso"], pm["coat_aniso"]), 64: pm["diff_rough"], 128: pm["disp_vd"]}
        bits = sum(bit for bit, v in used.items() if np.any(np.asarray(v) != 0.0))
        for g in matgraph.graphs(self.scene):
            bits |= 0 if g is None else g.lobe_bits
        return bits

    # film v2: leave brick-field code out of the program for a scene of meshes only (ORRUNRENDER_MESH_ONLY=0: keep it)
    mesh_only = os.environ.get("ORRUNRENDER_MESH_ONLY", "1") != "0"

    # Subsurface walk guard (sss.slang). A film kernel runs a whole path in one GPU thread, and on the grown body a few
    # skin walks went 256-293 steps deep into the body: single paths of ~1.7 s on a 4090, so any slice holding one
    # passed the Windows GPU timeout (docs/plans/film-second-render-tdr.md). With the guard on, a walk past
    # walk_rr_start steps goes on with probability walk_rr_keep a step (its weight divided by it: the expected picture
    # is unchanged, only noise) and stops at walk_max_steps (a walk that far: ~1e-3 of those past the start). On where
    # slicing is (Windows); elsewhere the walks are as before (256 steps, no roulette: the frozen Warp references).
    # Film v2: off everywhere by default. The guard's cap (96 steps) biases skin a little and its roulette adds noise
    # (gate run 50619653678: the head's error a sample 4.7x Cycles' with it); with the kernel ~5x faster the deepest
    # walks cost well under the Windows timeout (ORRUNRENDER_WALK_GUARD=1 turns it back on).
    walk_guard = os.environ.get("ORRUNRENDER_WALK_GUARD", "0") == "1"
    walk_rr_start, walk_rr_keep, walk_max_steps = 32, 0.9, 96

    def sss_constants(self):
        """The module exporting sss.slang's walk guard, or None with the guard off."""
        gf, trr = float(self.walk_guided), int(self.walk_thr_rr)
        if not self.walk_guard and gf == 0.5 and trr == 0:
            return None
        src = f"export static const float SSS_GUIDED_FRACTION = {gf!r};\nexport static const int SSS_THR_RR = {trr};\n"
        name = f"film_walk_g{int(gf * 1000)}_t{trr}"
        if self.walk_guard:
            n0, keep, n1 = int(self.walk_rr_start), float(self.walk_rr_keep), int(self.walk_max_steps)
            name += f"_{n0}_{int(keep * 1000)}_{n1}"
            src += (f"export static const int SSS_MAX_STEPS = {n1};\nexport static const int SSS_RR_START = {n0};\n"
                    f"export static const float SSS_RR_KEEP = {keep!r};\n")
        return self.dev.load_module_from_source(name, src)

    # walk sampling knobs (sss.slang): the Dwivedi-guided share of steps, throughput roulette from this step (0: off)
    walk_guided = 0.5
    walk_thr_rr = 24  # 4090 gate 50626887539: head +13%, hand +9%, body -2% (noise), unbiased

    def camera_constants(self):
        """The module that turns lens.slang on (and holds a camera written by the user), or None for a plain camera."""
        if not getattr(self, "has_film_camera", False):
            return None
        src = "export static const bool CAM_X = true;\n"
        if not self._camera_code:
            return self.dev.load_module_from_source("film_camera_on", src)
        import hashlib

        from ..lens import CUSTOM_WRAP

        name = "film_camera_" + hashlib.sha256(self._camera_code.encode()).hexdigest()[:16]
        return self.dev.load_module_from_source(name, CUSTOM_WRAP.format(code=self._camera_code) + src)

    def link(self, modules: list, entries: list):
        extra = [m for m in (self.ntc_constants(), self.scene_constants(), self.sss_constants(), self.camera_constants())
                 if m is not None]
        return kept_program(self.dev, list(modules) + extra, entries)

    def load_program(self, file: str, entries: list):
        return self.link([self.dev.load_module(file)], entries)

    def _ntc_allowed(self) -> bool:
        """not in spectral mode: its per-texel spectra are uplifted from the texel tiles"""
        return not self.spectral

    def _frame(self, sample0: int, n: int, seed: int) -> dict:
        sc = self.scene
        cam = sc.camera
        pos, right, up, fwd = (np.asarray(v, np.float64) for v in cam.basis())
        th = math.tan(math.radians(cam.fov_deg) / 2)
        lens_r, focus = cam.lens(sc.unit_scale) if hasattr(cam, "lens") else (0.0, 0.0)
        return {
            "cam_pos": spy.float4(*pos, th), "cam_right": spy.float4(*right, 0.0),
            "cam_up": spy.float4(*up, float(lens_r)), "cam_fwd": spy.float4(*fwd, float(focus)), "env": spy.float4(*map(float, sc.environment), 0.0),
            "width": self.width, "height": self.height, "max_bounces": int(sc.max_bounces), "sample0": int(sample0),
            "n_samples": int(n), "seed": int(seed), "pix0": 0,
            "pix_n": self.width * self.height, "row_stride": 1, **self._motion_frame(), **self._control_frame(),
            "clamp_direct": float(self.clamp_direct), "clamp_indirect": float(self.clamp_indirect),
            "whole": self._whole(), "adapt_n": 0, "adapt_half": int(self.adaptive_threshold > 0.0),
        }

    # a tile of a larger picture: its samples are then the ones the whole picture takes there (the camera's film has the region)
    tile = False

    def _whole(self):
        reg = self.scene.camera.film.region if self.tile and self.scene.camera.film is not None else None
        return spy.int4(*(int(v) for v in reg or (0, 0, 0, 0)))

    def _sums(self) -> dict:
        """The buffers that hold what the samples so far add up to."""
        names = [*(("g_passes", "g_lg") if self.use_passes else ()), *(("g_film_a",) if self.has_alpha else ()),
                 *(("g_guide",) if self.use_guides else ()), "g_half"]
        return {"accum": self.accum, **{k: self.bufs[k] for k in names if k in self.bufs}}

    def state(self) -> dict[str, np.ndarray]:
        """Everything the samples so far add up to: ``resume`` with it goes on as if the render had never stopped."""
        out = {k: b.to_numpy().view(np.float32).copy() for k, b in self._sums().items()}
        out["count"] = np.array([self.samples, int(self._adapted), self.glass_done], np.int64)
        return out

    def resume(self, state) -> bool:
        """Go on from a ``state``. False, with nothing changed: it is from another picture."""
        sums = self._sums()
        if set(state) != {*sums, "count"} or any(state[k].nbytes != b.size for k, b in sums.items()):
            return False
        for k, b in sums.items():
            b.copy_from_numpy(np.ascontiguousarray(state[k]))
        self.samples, self._adapted = int(state["count"][0]), bool(state["count"][1])
        self.glass_done = int(state["count"][2])
        self._glass_n = None
        return True

    def _motion_frame(self) -> dict:
        keys = getattr(self, "_cam_keys", None)
        out = {"motion": (2 if keys is not None else 1) if self.has_motion else 0}
        for j in range(3):
            p, q, th = keys[j] if keys is not None else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 0.0)
            out[f"cam_mp{j}"] = spy.float4(*map(float, p), float(th))
            out[f"cam_mq{j}"] = spy.float4(*map(float, q))
        return out

    _has_rt = False  # film frames have no FR4 real-time block

    def _bind(self, cur, frame: dict) -> None:
        cur["R"] = self.res
        cur["g_film"] = frame

    def render(self, spp: int, seed: int = 0, chunk: int = 16, _image: bool = True):
        self._glass_n = None  # more of the frame may show more glass
        cam = self.scene.camera
        px = 2.0 * math.tan(math.radians(cam.fov_deg) / 2) / whole_width(cam)
        if px != self.flags["g_px_angle"]:  # FR6: the relief's footprint fade follows the camera
            self.flags["g_px_angle"] = px
            spy.ShaderCursor(self.res)["g_px_angle"] = px
        if self.slice_s <= 0.0 and self._rg is None and self.adaptive_threshold <= 0.0 \
                and not self.has_catcher:
            return super().render(spp, seed=seed, chunk=chunk, _image=_image)
        t0 = time.perf_counter()
        if self.has_catcher:  # what falls on a catcher, with everything and with nothing but the lights
            self._render_sliced(spp, seed, chunk)
            self._catch_only = True
            try:
                self._render_sliced(spp, seed, chunk)
            finally:
                self._catch_only = False
        elif self.adaptive_threshold > 0.0:  # (a catcher's noise is not in the picture yet: no early stop with one)
            self._render_adaptive(spp, seed, chunk)
        else:
            self._render_sliced(spp, seed, chunk)
        self.seconds += time.perf_counter() - t0
        self.samples += spp
        return self.image() if _image else None

    # Render settings: adaptive sampling (Cycles' Sampling > Noise Threshold / Min Samples). 0 = off. Each pixel keeps
    # sampling until its error estimate (Cycles': |full mean - odd-sample mean| over sqrt(mean), summed over RGB) is
    # under the threshold, checked every adaptive_step samples after min samples; neighbours of a noisy pixel keep
    # going too. render(spp) then gives at most spp samples a pixel (accum w counts each pixel's).
    adaptive_threshold = 0.0
    adaptive_min_samples = 0  # 0: automatic, as Cycles (16 / threshold^0.3, at least 4)
    adaptive_step = 8
    _adapted = False  # some pixel stopped early: means divide by each pixel's own count

    def min_samples(self) -> int:
        if self.adaptive_min_samples > 0:
            return int(self.adaptive_min_samples)
        return max(4, math.ceil(16.0 / self.adaptive_threshold ** 0.3))

    def converged(self) -> np.ndarray:
        """(h, w) bool: the pixels whose error estimate is under adaptive_threshold (before the neighbour rule)."""
        h, w = self.height, self.width
        acc = self.accum.to_numpy().view(np.float32).reshape(h * w, 4).astype(np.float64)
        odd = self.bufs["g_half"].to_numpy().view(np.float32).reshape(h * w, 4)[:, :3].astype(np.float64)
        n = np.maximum(acc[:, 3], 1.0)
        i = acc[:, :3] / n[:, None]
        a = 2.0 * odd / n[:, None]
        err = np.abs(i - a).sum(1) / (1.0e-4 + np.sqrt(np.maximum(i.sum(1), 0.0)))
        return (err < self.adaptive_threshold).reshape(h, w)

    def _render_adaptive(self, spp: int, seed: int, chunk: int) -> None:
        self._glass_n = None  # g_active is this's now
        if self.film_stats:  # FILM_STATS writes its counts into g_half, the odd-sample half adaptive sampling reads
            raise ValueError("film_stats (profiling) and adaptive sampling share g_half: use one at a time")
        h, w = self.height, self.width
        npix = h * w
        done = 0
        self._adapted = True  # pixels may end with different counts (even all converged before spp)
        first = min(spp, max(self.min_samples() - self.samples, 0))
        if first > 0:
            self._render_sliced(first, seed, chunk)
            done = first
        order = np.random.default_rng(12345).permutation(npix).astype(np.int32)  # slices mix the frame's costs
        while done < spp:
            busy = ~self.converged()
            # Cycles' neighbour rule: a noisy pixel keeps its 8 neighbours sampling (no hard edges in the noise)
            b = np.pad(busy, 1)
            busy = np.zeros_like(busy)
            for dy in (0, 1, 2):
                for dx in (0, 1, 2):
                    busy |= b[dy:dy + h, dx:dx + w]
            act = order[busy.reshape(-1)[order]]
            if act.size == 0:
                break
            n = min(self.adaptive_step, spp - done)
            if act.size < npix:
                self.bufs["g_active"].copy_from_numpy(np.ascontiguousarray(act))
                self._render_sliced(n, seed, chunk, active=int(act.size), sample0=self.samples + done)
            else:
                self._render_sliced(n, seed, chunk, sample0=self.samples + done)
            done += n
        self.adaptive_samples = done  # the most any pixel took this call

    # Render settings: Glass Samples. Noise sits where the camera looks into glass, so those pixels alone go on past
    # the frame's samples. The film marks them as it goes (film.slang glass_seen).
    glass_done = 0  # the extra samples the glass pixels have
    _glass_n: int | None = None  # how many of them g_active lists; None: not listed (or written over) yet

    def glass_mask(self, grow: int = 2) -> np.ndarray:
        """(h, w) bool: the pixels in which a camera sample saw glass, widened by ``grow`` pixels so the denoiser
        meets no step in the noise right at the glass's edge."""
        h, w = self.height, self.width
        mark = self.bufs["g_half"].to_numpy().view(np.float32).reshape(h, w, 4)[..., 3]
        if self.glass_done:  # held as the first glass pass had it, so every pixel in it gets the same count
            return mark == 2.0
        seen = mark > 0.0
        for _ in range(grow):
            b = np.pad(seen, 1)
            rows = b[:-2] | b[1:-1] | b[2:]
            seen = rows[:, :-2] | rows[:, 1:-1] | rows[:, 2:]
        return seen

    def render_glass(self, spp: int, seed: int = 0, chunk: int = 16, first: int | None = None) -> int:
        """``spp`` more samples for the glass pixels alone, on top of the frame's, whose sample numbers end before
        ``first`` (default: the samples so far). Returns how many pixels got them
        (0: the picture shows no glass, or it has a shadow catcher, whose two halves can't be topped up)."""
        if self.has_catcher or self.samples <= 0 or spp <= 0:
            return 0
        if self._glass_n is None:  # once a render: the mask is a whole-frame read, too slow to make every step
            mask = self.glass_mask()
            act = np.flatnonzero(mask.reshape(-1))
            if act.size and not self.glass_done:  # hold it (in g_half.w, which a kept render carries): 2 in, 0 out
                half = self.bufs["g_half"].to_numpy().view(np.float32).reshape(self.height, self.width, 4).copy()
                half[..., 3] = np.where(mask, 2.0, 0.0)
                self.bufs["g_half"].copy_from_numpy(half.reshape(-1))
            if act.size:
                buf = np.zeros(self.width * self.height, np.int32)
                buf[: act.size] = np.random.default_rng(12345).permutation(act)  # slices mix the glass's costs
                self.bufs["g_active"].copy_from_numpy(buf)
            self._glass_n = int(act.size)
        if not self._glass_n:
            return 0
        t0 = time.perf_counter()
        self._adapted = True
        self._render_sliced(spp, seed, chunk, active=self._glass_n, sample0=(self.samples if first is None else first) + self.glass_done)
        self.glass_done += spp
        self.seconds += time.perf_counter() - t0
        return self._glass_n

    def sample_counts(self) -> np.ndarray:
        """(h, w) float64: samples each pixel has (equal to ``samples`` unless adaptive sampling stopped some)."""
        if not self._adapted:
            return np.full((self.height, self.width), float(self.samples))
        acc = self.accum.to_numpy().view(np.float32).reshape(self.height, self.width, 4)
        return acc[..., 3].astype(np.float64)

    def _den(self):
        """What the running sums divide by: the sample count, or each pixel's own (h, w, 1) after adaptive stops."""
        if not self._adapted:
            return max(self.samples, 1)
        return np.maximum(self.sample_counts(), 1.0)[..., None]

    # Windows resets the GPU (TDR, "device lost") when the GPU can't finish or be preempted within ~2 s, and a
    # slow scene's one sample at 1024 px can take that long; Windows also stops a process from making devices
    # after a few resets. So there every dispatch is its own submission, sized to about slice_s of GPU time:
    # a slice of the frame's pixels at one sample, or, once a whole frame is quicker than that, several samples.
    # Small slices starve a big GPU (a 4090 keeps ~200k threads in flight, and a slice lasts as long as its
    # slowest path), so a slice is never under slice_min pixels; and slice_depth submissions stay queued, so the
    # GPU never idles while the host waits, binds and records the next one. The AOV / denoiser-guide pass (aov.py) is sliced the same way.
    slice_s = float(os.environ.get("ORRUNRENDER_SLICE_MS", "500" if os.name == "nt" else "0")) / 1000.0
    slice_min = int(os.environ.get("ORRUNRENDER_SLICE_MIN_PX", str(1 << 17)))
    slice_depth = max(1, int(os.environ.get("ORRUNRENDER_SLICE_DEPTH", "2")))
    slice_first = 1 << 13  # pixels in a kernel's first slices; the size then follows the measured rate
    _slice: tuple[int, int] | None = None  # (pixels, samples) of the last beauty dispatch; also the first guess
    slice_max_s = 0.0  # the longest sliced dispatch so far, GPU seconds (logs; under ~1 s keeps clear of TDR)
    # Checked between sliced dispatches: True stops the render (RenderAborted, the frame's sample count unchanged
    # and its running sum part-way: clear() before the next one). The progressive preview (film_preview.py) uses it.
    abort = None

    def row_stride(self) -> int:
        """Slices walk the rows in this stride (mod height; coprime with it, near the golden ratio of it), so a slice
        holds rows from all over the frame and costs about its share of the frame. In plain row order a slice ran
        over sky rows and the next, sized from it, over the body: slices of 2+ s on a 4090 (grown-body film)."""
        h = self.height
        s = max(1, round(0.618 * h))
        while math.gcd(s, h) != 1:
            s += 1
        return s

    def _render_sliced(self, spp: int, seed: int, chunk: int, active: int = 0, sample0: int | None = None) -> None:
        base = self.samples if sample0 is None else sample0

        def record(enc, s0: int, n: int, p0: int, m: int) -> None:
            frame = self._frame(base + s0, n, seed)
            frame["pix0"], frame["pix_n"] = p0, m
            frame["adapt_n"] = active
            frame["row_stride"] = self.row_stride() if not active and (p0 or m < self.width * self.height) else 1
            rows = [DISPATCH_W, (m + DISPATCH_W - 1) // DISPATCH_W, 1]
            if self._rg is not None:
                with enc.begin_ray_tracing_pass() as pe:
                    self._bind(spy.ShaderCursor(pe.bind_pipeline(*self._rg)), frame)
                    pe.dispatch_rays(0, rows)
                return
            with enc.begin_compute_pass() as pe:
                so = pe.bind_pipeline(self.kernel.pipeline)
                self._bind(spy.ShaderCursor(so), frame)
                pe.dispatch(rows)

        tile_k = self._sliced("film", spp, chunk, record, abort=self.abort, npix=active or None)
        if not active:
            self._slice = tile_k

    def _sliced(self, key: str, spp: int, chunk: int, record, after_pass=None, abort=None,
                npix: int | None = None) -> tuple[int, int]:
        """Dispatch ``spp`` samples of the frame in slices of about ``slice_s`` GPU seconds each, one submission a
        slice. ``record(encoder, s0, n, pix0, pix_n)`` records one dispatch of samples s0..s0+n-1 over pixels
        pix0..pix0+pix_n-1. ``after_pass(s0, n)`` (optional) runs once a pass over the whole frame has finished on
        the GPU. ``key`` names the kernel whose slice size is learnt (kept until clear()). Returns its (pixels,
        samples) a dispatch."""
        npix = npix or self.width * self.height  # adaptive sampling: the active pixels' count
        floor = min(npix, max(64, self.slice_min))
        learnt = self.__dict__.setdefault("_learnt", {})
        self.__dict__.setdefault("slice_log", [])  # (kernel, first pixel, pixels, GPU seconds) of every slice
        if key not in learnt:  # first a few pixels: 128k of a skin close-up took a 4080 past the limit at once
            learnt[key] = self._slice if key == "film" and self._slice else (min(npix, floor, self.slice_first), 1)
        tile, k = learnt[key]
        tile = min(tile, npix)
        timed = self.slice_s > 0.0
        if not timed:  # Linux: no GPU watchdog, whole frames of chunk samples (the ray-tracing pipeline runs here too)
            tile, k = npix, max(chunk, 1)
        queued: list[tuple[int, int, int]] = []  # (submission id, first pixel, pixels) in submission order
        last = time.perf_counter()
        done = 0

        def retire() -> tuple[int, float]:
            nonlocal last
            sid, q0, m = queued.pop(0)
            self.dev.wait_for_submit(sid)
            now = time.perf_counter()
            # with submissions queued the GPU ran this one alone since the one before finished
            dt, last = max(now - last, 1.0e-4), now
            self.slice_max_s = max(self.slice_max_s, dt)
            if len(self.slice_log) < 200_000:
                self.slice_log.append((key, q0, m, dt))
            return m, dt

        while done < spp:
            n = min(k, spp - done) if tile >= npix else 1
            p0 = 0
            while p0 < npix:
                m = min(tile, npix - p0)
                enc = self.dev.create_command_encoder()
                if any(q0 < p0 + m and p0 < q0 + qm for _, q0, qm in queued):  # pixels still being written
                    enc.global_barrier()
                record(enc, done, n, p0, m)
                if not queued:
                    last = time.perf_counter()
                queued.append((self.dev.submit_command_buffer(enc.finish()), p0, m))
                p0 += m
                if abort is not None and abort():
                    while queued:
                        retire()
                    raise RenderAborted("film render stopped part-way")
                if len(queued) < self.slice_depth:
                    continue
                mt, dt = retire()
                if not timed:
                    continue
                f = min(max(self.slice_s / dt, 0.25), 1.5)  # adapt, gently, by the slice just finished
                if tile >= npix and (f >= 1.0 or n > 1):  # whole frames: change the samples a dispatch
                    # samples may double: a whole frame well under budget stays far from the limit
                    k = min(max(chunk, 1), max(1, int(n * min(max(self.slice_s / dt, 0.25), 2.0))))
                else:  # one sample: change the slice
                    # the floor only while a floor-size slice fits the budget at this slice's rate: on the grown body
                    # 128k pixels of skin took 2.6-3 s on a 4090 (device lost), with the floor holding them there
                    lo = floor if dt / mt * floor <= self.slice_s else 64
                    tile, k = min(npix, max(lo, int(mt * f))), 1
            done += n
            if after_pass is not None:
                while queued:
                    retire()
                after_pass(done - n, n)
        while queued:
            retire()
        if timed and npix == self.width * self.height:  # a pass over fewer (adaptive) pixels: keep the frame's
            learnt[key] = (tile, k)
        return tile, k

    # -- results ----------------------------------------------------------------------------------------------------
    def clear(self) -> None:
        super().clear()
        self._guides = None  # a new camera or scene needs new denoiser guides
        self.__dict__.pop("_learnt", None)  # and its pixels cost differently
        if getattr(self, "use_passes", 0) and hasattr(self, "bufs"):
            for k in ("g_passes", "g_lg"):
                b = self.bufs[k]
                b.copy_from_numpy(np.zeros(b.size // 4, np.float32))
        if getattr(self, "has_alpha", False) and hasattr(self, "bufs"):
            b = self.bufs["g_film_a"]
            b.copy_from_numpy(np.zeros(b.size // 4, np.float32))
        if getattr(self, "use_guides", 0) and hasattr(self, "bufs"):
            b = self.bufs["g_guide"]
            b.copy_from_numpy(np.zeros(b.size // 4, np.float32))
        if hasattr(self, "bufs") and "g_half" in self.bufs:
            b = self.bufs["g_half"]
            b.copy_from_numpy(np.zeros(b.size // 4, np.float32))
        self._adapted = False
        self.glass_done = 0
        self._glass_n = None

    def reset(self) -> None:
        self.clear()
        self.seconds = 0.0

    def light_passes(self, space: str = "srgb") -> dict[str, np.ndarray]:
        """Running means of the light passes (``passes=True``; zeros otherwise), as ``Renderer.light_passes``."""
        h, w = self.height, self.width
        if not self.use_passes:
            return {k: np.zeros((h, w, 3), np.float32) for k in PASS_NAMES}
        raw = self.bufs["g_passes"].to_numpy().view(np.float32).reshape(len(PASS_NAMES), h, w, 4)[..., :3]
        raw = raw.astype(np.float64) / self._den()
        return {k: self._space(raw[i], space, self.spectral) for i, k in enumerate(PASS_NAMES)}

    def light_group_images(self, space: str = "srgb") -> dict[str, np.ndarray]:
        if not self.light_groups or not self.use_passes:
            return {}
        h, w = self.height, self.width
        raw = self.bufs["g_lg"].to_numpy().view(np.float32)[: self.n_groups * h * w * 4]
        raw = raw.reshape(self.n_groups, h, w, 4)[..., :3].astype(np.float64) / self._den()
        return {g: self._space(raw[i], space, self.spectral) for i, g in enumerate(self.light_groups)}

    def alpha(self) -> np.ndarray:
        """(h, w) float32: how much of each pixel is covered (1 without a transparent film, holdouts or catchers)."""
        if not self.has_alpha:
            return np.ones((self.height, self.width), np.float32)
        return np.clip(1.0 - self._film_parts()[0], 0.0, 1.0).astype(np.float32)

    def _film_parts(self) -> tuple[np.ndarray, np.ndarray]:
        """What the catchers and the sky behind them add: how much shows through (h, w) and light (h, w, 3), means."""
        h, w = self.height, self.width
        g = self.bufs["g_film_a"].to_numpy().view(np.float32).reshape(3, h * w, 4).astype(np.float64)
        n = np.asarray(self._den()).reshape(-1, 1) if isinstance(self._den(), np.ndarray) else self._den()
        clear = g[0, :, 3] / (n[:, 0] if isinstance(n, np.ndarray) else n)
        light = np.zeros((h * w, 3))
        if self.has_catcher:
            lit, bare = g[1, :, :3], g[2, :, :3]
            keep = np.clip(np.where(bare > 1e-9, lit / np.maximum(bare, 1e-9), 1.0), 0.0, 1.0)
            if self.controls.transparent:
                clear = clear + g[1, :, 3] / (n[:, 0] if isinstance(n, np.ndarray) else n) * keep.mean(1)
            light = g[0, :, :3] / n * keep
        return clear.reshape(h, w), light.reshape(h, w, 3)

    def image(self, space: str = "srgb") -> np.ndarray:
        if self.has_catcher and not self.controls.transparent:
            a = self.accum.to_numpy().view(np.float32).reshape(self.height, self.width, 4)[..., :3].astype(np.float64)
            return self._space(a / self._den() + self._film_parts()[1], space, self.spectral)
        if self._adapted:
            a = self.accum.to_numpy().view(np.float32).reshape(self.height, self.width, 4)[..., :3]
            return self._space(a.astype(np.float64) / self._den(), space, self.spectral)
        if self.lean_image and space == "srgb" and not self.spectral:
            # the same float32 values (the mean in float64, rounded once) without the float64 frame copies:
            # image() at 512 px took 30-40 ms on Obelisk, a render() call's whole fixed cost (film_v4_fixed.py)
            a = self.accum.to_numpy().view(np.float32).reshape(self.height, self.width, 4)[..., :3]
            out = np.empty(a.shape, np.float32)
            np.true_divide(a, np.float64(max(self.samples, 1)), out=out, dtype=np.float64, casting="unsafe")
            return out
        return self._space(super().image().astype(np.float64), space, self.spectral)

    lean_image = os.environ.get("ORRUNRENDER_LEAN_IMAGE", "1") != "0"

    _guides: tuple[np.ndarray, np.ndarray] | None = None

    def denoise_guides(self, spp: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """What the denoiser looks at beside the picture: (albedo, normal)."""
        from .aov import denoise_features

        if self.use_guides and self.samples > 0:
            return self.guides()
        if self._guides is None:
            self._guides = denoise_features(self, spp)
        return self._guides

    def denoised(self, space: str = "srgb", quality: str = "high", guide_spp: int = 16,
                 device: str = "default", see: str = "both", prefilter: str = "fast") -> np.ndarray:
        """The running mean through Open Image Denoise (``orrunrender.oidn``, the ``oidn`` component), guided by
        ``denoise_guides`` (``guide_spp``: first-hit samples a pixel, where the film has none of its own). Raises
        ``oidn.DenoiseError`` when the library is missing. ``quality``: high (finals), balanced or fast.
        ``see``: which guides it gets: both, albedo or none; ``prefilter``: how they are cleaned (``oidn.denoise``)."""
        from .. import oidn

        alb, nrm = self.denoise_guides(guide_spp)
        out = oidn.denoise(self.image("srgb"), alb if see != "none" else None, nrm if see == "both" else None, hdr=True, quality=quality, prefilter=prefilter,
                           device=device)
        return self._space(out.astype(np.float64), space)

    def guides(self) -> tuple[np.ndarray, np.ndarray]:
        """(albedo, normal), each (h, w, 3) float32: the means over the samples so far of what they saw first
        (``guides=True``; sky: its colour in albedo, 0 in normal). As ``aov.denoise_features``, but what is seen
        through clear glass or in a mirror stands in for the glass, tinted by it (film.slang guide_add)."""
        h, w = self.height, self.width
        g = self.bufs["g_guide"].to_numpy().view(np.float32).reshape(2, h * w, 4).astype(np.float64)
        n = self._den()
        n = n.reshape(h * w, 1) if isinstance(n, np.ndarray) else n
        alb = np.clip(g[0, :, :3] / n, 0.0, 1.0)
        nrm = g[1, :, :3] / np.maximum(g[0, :, 3:4], 1e-6)  # (by the weight of what was seen)
        return alb.astype(np.float32).reshape(h, w, 3), nrm.astype(np.float32).reshape(h, w, 3)

    @staticmethod
    def _space(img: np.ndarray, space: str, xyz: bool = False) -> np.ndarray:
        """As Renderer.image: the RGB kernel accumulates linear Rec.709, the spectral one CIE XYZ."""
        from .. import spectral as sp

        if not xyz and space == "srgb":
            return img.astype(np.float32)
        return sp.xyz_to(img if xyz else img @ sp.SRGB_TO_XYZ.T, space)
