# SPDX-License-Identifier: GPL-3.0-or-later
"""The FR1 path tracer core of Orrun Render in Slang, driven through SlangPy: one source (pt.slang, field.slang,
principled.slang) for Vulkan and D3D12. ``SlangRenderer(scene, api).render(spp, seed)`` mirrors
``orrunrender.render.Renderer.render`` for scenes of field instances under a sun and a constant sky, so the two
can be compared image for image.

Bricks: each store is one BLAS of its level-0 brick boxes (procedural AABBs), a TLAS holds the instances. Brick
lookups by coordinate (tile neighbours, the smooth normal's diagonal stencil, sharp-edge records) use the shared
brick page table of docs/BRICK_LAYOUT.md, built by ``orrunfx.unified.layout.build_np`` (one layout, every reader).
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import slangpy as spy

HERE = Path(__file__).resolve().parent
DEVICE_TYPES = {"vulkan": spy.DeviceType.vulkan, "d3d12": spy.DeviceType.d3d12}
BUF = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
AS_IN = spy.BufferUsage.shader_resource | spy.BufferUsage.acceleration_structure_build_input
DISPATCH_W = 4096
NONE = np.uint32(0xFFFFFFFF)
MAX_LEVELS = 9  # StoreInfo.child_lo/hi hold levels 1..8

STORE_DT = np.dtype([("cell", "<f4"), ("base", "<i4"), ("levels", "<i4"), ("top_base", "<i4"), ("top0", "<i4", 4),
                     ("dims", "<i4", 4), ("pad", "<i4", 4)])
INST_DT = np.dtype([("store", "<i4"), ("mat", "<i4"), ("nax", "<i4"), ("pad", "<i4"), ("r", "<i4", 4),
                    ("t0", "<i4", 4), ("w2o", "<f4", (3, 4))])
PMAT_DT = np.dtype([(k, "<f4") for k in ("metallic", "roughness", "ior", "spec_level", "transmission", "coat_w",
                                         "coat_rough", "coat_ior", "sheen_w", "sheen_rough", "pad0", "pad1")])
assert STORE_DT.itemsize == 64 and INST_DT.itemsize == 96 and PMAT_DT.itemsize == 48


def make_device(api: str, cache: Path | None = None, salt: int | None = None) -> spy.Device:
    """``salt``: a number compiled into the program (cold-compile measurements: no cache can serve it)."""
    opts = spy.SlangCompilerOptions()
    opts.include_paths = [HERE]
    if salt is not None:
        opts.defines = {"COLD_SALT": str(int(salt))}
    if os.environ.get("ORRUN_SHADER_MODEL"):  # e.g. sm_6_6 (diagnostics)
        opts.shader_model = getattr(spy.ShaderModel, os.environ["ORRUN_SHADER_MODEL"])
    if os.environ.get("ORRUN_GPU_DUMP"):  # write the generated HLSL/SPIR-V next to this prefix (diagnostics)
        opts.dump_intermediates = True
        opts.dump_intermediates_prefix = os.environ["ORRUN_GPU_DUMP"]
    kw = {}
    if cache is not None:
        kw["shader_cache_path"] = str(cache)
    debug = os.environ.get("ORRUN_GPU_DEBUG") == "1"  # driver validation layers (diagnostics)
    return spy.Device(type=DEVICE_TYPES[api], enable_debug_layers=debug, enable_hot_reload=False,
                      compiler_options=opts, **kw)


def _build(device, desc, kind):
    sizes = device.get_acceleration_structure_sizes(desc)
    scratch = device.create_buffer(size=max(sizes.scratch_size, 256), usage=spy.BufferUsage.unordered_access)
    acc = device.create_acceleration_structure(kind=kind, size=sizes.acceleration_structure_size)
    enc = device.create_command_encoder()
    enc.build_acceleration_structure(desc=desc, dst=acc, src=None, scratch_buffer=scratch)
    device.submit_command_buffer(enc.finish())
    device.wait()
    return acc


def _aabb_blas(device, lo: np.ndarray, hi: np.ndarray):
    boxes = np.ascontiguousarray(np.concatenate([lo, hi], 1).astype(np.float32))
    buf = device.create_buffer(usage=AS_IN, data=boxes)
    g = spy.AccelerationStructureBuildInputProceduralPrimitives()
    g.aabb_buffers = [spy.BufferOffsetPair(buf)]
    g.aabb_stride = 24
    g.primitive_count = len(boxes)
    g.flags = spy.AccelerationStructureGeometryFlags.opaque
    d = spy.AccelerationStructureBuildDesc()
    d.inputs = [g]
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.bottom_level), buf


def _tlas(device, blases, mats):
    il = device.create_acceleration_structure_instance_list(len(mats))
    for k, (m, blas) in enumerate(zip(mats, blases)):
        il.write(k, {"transform": spy.float3x4(np.asarray(m, np.float32)), "instance_id": k,
                     "instance_mask": 0xFF, "instance_contribution_to_hit_group_index": 0,
                     "flags": spy.AccelerationStructureInstanceFlags.none, "acceleration_structure": blas.handle})
    d = spy.AccelerationStructureBuildDesc({"inputs": [il.build_input_instances()]})
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.top_level), il


def _tlas_entries(device, entries, mats):
    """TLAS of (instance, level, blas, mask) entries; the instance id carries instance | level << 20."""
    il = device.create_acceleration_structure_instance_list(max(len(entries), 1))
    for j, (k, lvl, blas, mask) in enumerate(entries):
        il.write(j, tlas_instance(mats[k], k, lvl, blas, mask))
    d = spy.AccelerationStructureBuildDesc({"inputs": [il.build_input_instances()]})
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.top_level), il


def tlas_instance(m, k: int, lvl: int, blas, mask: int) -> dict:
    return {"transform": spy.float3x4(np.asarray(m, np.float32)), "instance_id": int(k) | (int(lvl) << 20),
            "instance_mask": int(mask), "instance_contribution_to_hit_group_index": 0,
            "flags": spy.AccelerationStructureInstanceFlags.none, "acceleration_structure": blas.handle}


def page_table(bs):
    """The brick index of one store (docs/BRICK_LAYOUT.md) from its level coords and level-0 edge cells."""
    from orrunfx.unified.layout import build_np

    coords = [np.ascontiguousarray(lv.coord, np.int64) for lv in bs.levels]
    top = coords[-1]
    top0 = top.min(0) if len(top) else np.zeros(3, np.int64)
    dims = (top.max(0) - top0 + 1) if len(top) else np.ones(3, np.int64)
    ec = np.asarray(getattr(bs.levels[0], "edge_cell", np.zeros(0)), np.int64)
    try:
        return build_np(coords, top0, dims, ec), len(coords)
    except ValueError:
        # a stand-in store whose coarser levels don't cover every brick (FR0's from_sdf keeps bricks by its own
        # rule): index level 0 alone, a one-level store under the same layout
        c0 = coords[0]
        t0 = c0.min(0)
        return build_np([c0], t0, c0.max(0) - t0 + 1, ec), 1


class SlangRenderer:
    """``api``: "vulkan" or "d3d12". Accepts scenes of field instances, materials (Lambert or Principled, no
    emission or subsurface), one optional sun and the constant environment."""

    def __init__(self, scene, api: str = "vulkan", device=None, field_normals: str = "smooth",
                 field_seam: float | None = None, field_ao: bool = False, field_filter: str | None = None,
                 field_lod: bool = False, field_lod_px: float = 1.0):
        from orrunrender import field as F
        from orrunrender import field_gpu as G
        from orrunrender import field_tiles as FT
        from orrunrender import principled as P
        from orrunrender.render import SOBOL_DIRECTIONS

        if scene.meshes or (scene.gaussians is not None and len(scene.gaussians)):
            raise ValueError("the Slang FR1 core renders field instances only (no meshes or splats yet)")
        if any(la.kind != "sun" for la in scene.lamps):
            raise ValueError("the Slang FR1 core has the sun only (no point, spot or area lamps yet)")
        for m in scene.materials:
            if m.is_emissive or m.subsurface > 0 or m.skin is not None:
                raise ValueError("the Slang FR1 core has no emissive or subsurface materials yet")
        self.api = api
        self.scene = scene
        self.timings: dict[str, float] = {}
        t_dev = time.perf_counter()
        self.dev = dev = device or make_device(api)
        self.timings["device_s"] = time.perf_counter() - t_dev
        self.keep: list = []
        cam = scene.camera
        self.width, self.height = int(cam.width), int(cam.height)

        # -- bricks, page tables, tiles (host side: numpy packing, then upload) ----------------------------------
        t0 = time.perf_counter()
        stores: dict[int, int] = {}
        st_child: list = []
        st_rows, apr_all, lo_all, nb_all, bc_all = [], [], [], [], []
        ix_top, ix_child, ix_slot, ix_bits, ix_first = [], [], [], [], []
        eh_all, ep_all, mask_all, tf_all = [], [], [], []
        tex = {name: [] for name in G.CHANNELS}
        tex_n = dict.fromkeys(G.CHANNELS, 0)
        st_r, st_t0, st_boxes = {}, {}, []
        st_levels: list[int] = []
        rows = top_n = child_rows = slots = n_edges = 0
        for inst in scene.fields:
            bs = inst.bricks
            if id(bs) in stores:
                continue
            si = len(st_rows)
            stores[id(bs)] = si
            c = bs.cell_at(0)
            lv = bs.levels[0]
            n = len(lv)
            blo = bs.origin + lv.coord * (F.BRICK * c)
            a = bs.apron(0)
            apr_all.append((np.ascontiguousarray(a.transpose(0, 3, 2, 1)).reshape(n, -1) / c).astype(np.float16))
            lo4 = np.zeros((n, 4), np.float32)
            lo4[:, :3] = blo
            lo_all.append(lo4)
            st_boxes.append((blo.astype(np.float32), (blo + F.BRICK * c).astype(np.float32)))
            nbr = np.full((n, 6), -1, np.int64)
            for k in range(3):
                e = np.zeros(3, np.int64)
                e[k] = 1
                nbr[:, 2 * k] = lv.find(lv.coord + e)
                nbr[:, 2 * k + 1] = lv.find(lv.coord - e)
            nb_all.append(np.where(nbr >= 0, nbr + rows, -1).astype(np.int32))
            bc = np.zeros((n, 4), np.int32)
            bc[:, :3] = lv.coord
            bc[:, 3] = si
            bc_all.append(bc)
            ix, levels = page_table(bs)
            st_levels.append(levels)
            if levels > MAX_LEVELS:
                raise ValueError(f"a store with {levels} levels (at most {MAX_LEVELS})")
            rec = np.zeros(1, STORE_DT)[0]
            rec["cell"], rec["base"], rec["levels"], rec["top_base"] = c, rows, levels, top_n
            rec["top0"][:3], rec["dims"][:3] = ix.top0, ix.dims
            sc_rows = np.full(8, -1, np.int32)
            ix_top.append(ix.top)
            top_n += len(ix.top)
            for lvl in range(1, levels):
                sc_rows[lvl - 1] = child_rows
                ix_child.append(ix.child[lvl].ravel())
                child_rows += len(ix.child[lvl])
            st_rows.append(rec)
            st_child.append(sc_rows)
            sl = ix.edge_slot.astype(np.int64)
            ix_slot.append(np.where(sl == 0xFFFFFFFF, 0xFFFFFFFF, sl + slots).astype(np.uint32))
            ix_bits.append(ix.edge_bits.ravel())
            ix_first.append((ix.edge_first.astype(np.int64) + n_edges).astype(np.uint32))
            slots += len(ix.edge_first)
            _, _, eh, ep = G.edge_arrays(lv)
            eh_all.append(eh)
            ep_all.append(ep.reshape(-1, 4))
            n_edges += len(eh)
            has_tiles = lv.facing is not None and lv.ntiles > 0
            mask_all.append(lv.facing.astype(np.int32) if has_tiles else np.zeros(n, np.int32))
            tf_all.append(lv.tile_first.astype(np.int32) if has_tiles else np.zeros(n, np.int32))
            rs, t0s = [], []
            for name in G.CHANNELS:
                ch = bs.channels.get(name)
                if not has_tiles or ch is None or name not in lv.tiles:
                    rs.append(0)
                    t0s.append(0)
                    continue
                rs.append(ch.r)
                t0s.append(tex_n[name])
                tex[name].append(FT.texels(bs, name, 0))
                tex_n[name] += lv.ntiles * ch.r * ch.r
            st_r[si], st_t0[si] = rs, t0s
            rows += n
        self.n_bricks = rows  # level-0 rows (the light cache and tiles index these)
        # FR5 levels of detail: each store's coarser levels as rows after every level-0 row (no edges, no tiles:
        # coarse hits shade from level 0), one BLAS per level; viewport camera rays pick a level by footprint
        lv_base = np.full((max(len(st_rows), 1), 9), -1, np.int32)
        lv_boxes: dict[tuple[int, int], tuple] = {}
        for bs_id, si in stores.items():
            lv_base[si, 0] = st_rows[si]["base"]
        if field_lod:
            by_id = {id(i.bricks): i.bricks for i in scene.fields}
            for bs_id, si in stores.items():
                bs = by_id[bs_id]
                for lvl in range(1, st_levels[si]):
                    lv = bs.levels[lvl]
                    n = len(lv)
                    if not n:
                        break
                    c = bs.cell_at(lvl)
                    blo = bs.origin + lv.coord * (F.BRICK * c)
                    apr_all.append((np.ascontiguousarray(bs.apron(lvl).transpose(0, 3, 2, 1)).reshape(n, -1) / c).astype(np.float16))
                    lo4 = np.zeros((n, 4), np.float32)
                    lo4[:, :3] = blo
                    lo_all.append(lo4)
                    lv_boxes[(si, lvl)] = (blo.astype(np.float32), (blo + F.BRICK * c).astype(np.float32))
                    nbr = np.full((n, 6), -1, np.int64)
                    for k in range(3):
                        e = np.zeros(3, np.int64)
                        e[k] = 1
                        nbr[:, 2 * k] = lv.find(lv.coord + e)
                        nbr[:, 2 * k + 1] = lv.find(lv.coord - e)
                    nb_all.append(np.where(nbr >= 0, nbr + rows, -1).astype(np.int32))
                    bc = np.zeros((n, 4), np.int32)
                    bc[:, :3] = lv.coord
                    bc[:, 3] = si | (lvl << 16)
                    bc_all.append(bc)
                    ix_slot.append(np.full(n, NONE, np.uint32))
                    mask_all.append(np.zeros(n, np.int32))
                    tf_all.append(np.zeros(n, np.int32))
                    lv_base[si, lvl] = rows
                    rows += n
        self.n_rows = rows  # every row, coarse levels included
        insts = np.zeros(len(scene.fields), INST_DT)
        mats = []
        for k, inst in enumerate(scene.fields):
            si = stores[id(inst.bricks)]
            m = np.eye(4)
            m[:3, :] = inst.matrix
            mats.append(m[:3, :])
            insts[k]["store"], insts[k]["mat"] = si, inst.material
            insts[k]["nax"] = int(getattr(inst.bricks.channels.get("normal"), "encoding", "") == "normal-axis")
            insts[k]["r"], insts[k]["t0"] = st_r[si], st_t0[si]
            insts[k]["w2o"] = np.linalg.inv(m)[:3, :]
        self.np_inst, self.inst_mats = insts, mats  # FR4 real-time: instance motion, cache layout
        inst_box = np.zeros((max(len(scene.fields), 1) * 2, 4), np.float32)
        for k, inst in enumerate(scene.fields):
            si = stores[id(inst.bricks)]
            lo, hi = st_boxes[si]
            inst_box[2 * k, :3] = lo.min(0) if len(lo) else 0.0
            inst_box[2 * k + 1, :3] = hi.max(0) if len(hi) else 0.0
            inst_box[2 * k, 3] = abs(np.linalg.det(np.asarray(inst.matrix, np.float64)[:3, :3])) ** (1.0 / 3.0)
            inst_box[2 * k + 1, 3] = int((lv_base[si] >= 0).sum())

        def cat(parts, dt, empty):
            parts = [np.asarray(p) for p in parts if len(p)]
            return np.ascontiguousarray(np.concatenate(parts).astype(dt)) if parts else np.asarray(empty, dt)

        col = cat([t.reshape(-1, t.shape[-1])[:, :3] for t in tex["colour"]], np.float64, np.zeros((0, 3)))
        rgba = np.full((max(len(col), 1), 4), 255, np.uint8)
        rgba[:len(col), :3] = np.clip(np.rint(col), 0, 255)
        rm = cat([t.reshape(-1, t.shape[-1])[:, :2] for t in tex["roughmetal"]], np.float64, np.zeros((0, 2))) / 255.0
        ao = cat([t.reshape(-1, t.shape[-1])[:, :1] for t in tex["occlusion"]], np.float64, np.zeros((0, 1))) / 255.0
        nrm = cat([t.reshape(-1, t.shape[-1])[:, :2] for t in tex["normal"]], np.float64, np.zeros((0, 2))) / 127.5 - 1.0
        arrays = {
            "g_store": np.array(st_rows, STORE_DT),
            "g_lv_base": lv_base.ravel(),
            "g_inst_box": inst_box,
            "g_inst": insts,
            "g_apron": cat(apr_all, np.float16, [0]).ravel(),
            "g_blo": cat(lo_all, np.float32, np.zeros((1, 4))),
            "g_nb": cat(nb_all, np.int32, [-1]).ravel(),
            "g_bcoord": cat(bc_all, np.int32, np.zeros((1, 4))),
            "g_store_child": cat(st_child, np.int32, [-1] * 8),
            "g_ix_top": cat(ix_top, np.uint32, [NONE]),
            "g_ix_child": cat(ix_child, np.uint32, [NONE] * 8),
            "g_ix_slot": cat(ix_slot, np.uint32, [NONE]),
            "g_ix_bits": cat(ix_bits, np.uint32, [0] * 16),
            "g_ix_first": cat(ix_first, np.uint32, [0]),
            "g_e_head": cat(eh_all, np.int32, [0]),
            "g_e_pl": cat(ep_all, np.float32, np.zeros((3, 4))),
            "g_b_mask": cat(mask_all, np.int32, [0]),
            "g_b_tfirst": cat(tf_all, np.int32, [0]),
            "g_tex_col": rgba.view(np.uint32).ravel(),
            "g_tex_rm": np.concatenate([rm.ravel(), [0.0]]).astype(np.float16),
            "g_tex_ao": np.concatenate([ao.ravel(), [1.0]]).astype(np.float16),
            "g_tex_nrm": np.concatenate([nrm.ravel(), [0.0]]).astype(np.float16),
        }
        # materials
        ms = scene.materials
        alb = np.zeros((len(ms), 4), np.float32)
        alb[:, :3] = [m.albedo for m in ms]
        pidx = np.full(len(ms), -1, np.int32)
        pms = []
        for i, m in enumerate(ms):
            if m.bsdf is not None:
                pidx[i] = len(pms)
                pms.append(m.bsdf)
        pm = np.zeros(max(len(pms), 1), PMAT_DT)
        for i, b in enumerate(pms):
            for k, v in zip(PMAT_DT.names[:10], b.scalars()):
                pm[i][k] = v
        tints = {}
        for name, key in (("g_p_spec", "specular_tint"), ("g_p_coat", "coat_tint"), ("g_p_sheen", "sheen_tint")):
            t = np.array([getattr(b, key) for b in pms] or [(1.0, 1.0, 1.0)], np.float64)
            tints[name] = np.concatenate([t, t.mean(1, keepdims=True)], 1).astype(np.float32)
        tab = P.tables()
        assert len(tab) == 134176 + 3072, "principled table layout changed: update principled.slang OFF_*"
        arrays.update(g_mat_albedo=alb, g_mat_pidx=pidx, g_pmats=pm, g_ptab=tab.astype(np.float32),
                      g_sobol=np.asarray(SOBOL_DIRECTIONS, np.uint32), **tints)
        self.timings["pack_s"] = time.perf_counter() - t0
        self.nbytes = int(sum(a.nbytes for a in arrays.values()))
        self.np_store = arrays["g_store"]

        t0 = time.perf_counter()
        self.bufs = {k: dev.create_buffer(usage=BUF, data=np.ascontiguousarray(v).reshape(-1).view(np.uint8))
                     for k, v in arrays.items()}
        self.timings["upload_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        blases = []
        for lo, hi in st_boxes:
            b, buf = _aabb_blas(dev, lo, hi)
            blases.append(b)
            self.keep.append(buf)
        # FR5: a field instance is one TLAS entry per uploaded level (id = instance | level << 20, mask 0x01 for
        # level 0, 1 << (1 + level) for coarse ones: ordinary rays see level 0 only)
        lv_blas = {}
        for (si, lvl), (lo, hi) in lv_boxes.items():
            b, buf = _aabb_blas(dev, lo, hi)
            lv_blas[(si, lvl)] = b
            self.keep += [b, buf]
        entries = []
        for k, inst in enumerate(scene.fields):
            si = stores[id(inst.bricks)]
            entries.append((k, 0, blases[si], 0x01))
            for lvl in range(1, 9):
                if (si, lvl) in lv_blas:
                    entries.append((k, lvl, lv_blas[(si, lvl)], 1 << min(1 + lvl, 7)))
        self.tlas, il = _tlas_entries(dev, entries, mats)
        self.il, self.il_entries = il, entries
        self.blases = blases
        self.keep += blases + [il]
        self.timings["bvh_s"] = time.perf_counter() - t0
        self.flags = {"g_lod": int(bool(field_lod) and bool(lv_boxes)), "g_lod_px": float(field_lod_px),
                      "g_smooth": 1 if field_normals == "smooth" else 0,
                      "g_seam": float(G.SEAM if field_seam is None else field_seam),
                      "g_ao": 1 if field_ao else 0,
                      "g_filt": G.FILTERS[field_filter or G.FILTER]}
        self.accum = dev.create_buffer(usage=BUF, element_count=self.width * self.height, struct_size=16)
        self.clear()

        # sun (Scene.with_lamp_geometry: the same parameters the Warp renderer uploads)
        sun = scene.with_lamp_geometry().sun
        self.sun = sun
        t0 = time.perf_counter()
        prog = dev.load_program("pt.slang", ["pt_main"])
        self.kernel = dev.create_compute_kernel(prog)
        self.timings["compile_s"] = time.perf_counter() - t0
        # the scene block R: written once here, then bound with one call a dispatch
        self.res = dev.create_shader_object(spy.ReflectionCursor(prog)["R"])
        self._fill(spy.ShaderCursor(self.res))
        # FR4: the real-time block RT (light cache + G-buffer); off for still renders (realtime.RealtimeFrame sets it)
        from .realtime import rt_off
        self.rt_obj, self._rt_keep = rt_off(dev, prog)
        self.prog = prog
        self.samples = 0
        self.seconds = 0.0

    def clear(self) -> None:
        self.accum.copy_from_numpy(np.zeros((self.width * self.height, 4), np.float32))
        self.samples = 0

    def _frame(self, sample0: int, n: int, seed: int) -> dict:
        sc = self.scene
        cam = sc.camera
        pos, right, up, fwd = (np.asarray(v, np.float64) for v in cam.basis())
        th = math.tan(math.radians(cam.fov_deg) / 2)
        sun = self.sun
        f = {
            "cam_pos": spy.float4(*pos, th), "cam_right": spy.float4(*right, 0.0), "cam_up": spy.float4(*up, 0.0),
            "cam_fwd": spy.float4(*fwd, 0.0), "env": spy.float4(*map(float, sc.environment), 0.0),
            "sun_dir": spy.float4(0.0, 0.0, 1.0, 1.0), "sun_rgb": spy.float4(0.0, 0.0, 0.0, 0.0),
            "width": self.width, "height": self.height, "max_bounces": int(sc.max_bounces), "sample0": int(sample0),
            "n_samples": int(n), "seed": int(seed), "sun_on": 0, "p_sun": 1.0,
        }
        if sun is not None:
            f["sun_dir"] = spy.float4(*map(float, sun["dir"]), float(sun["cos"]))
            f["sun_rgb"] = spy.float4(*map(float, sun["rgb"]), float(sun["pdf"]))
            f["sun_on"] = 1
        return f

    def _fill(self, cur) -> None:
        cur["g_tlas"] = self.tlas
        for k, v in self.bufs.items():
            cur[k] = v
        for k, v in self.flags.items():
            cur[k] = v
        cur["g_accum"] = self.accum
        cur["g_dispatch_w"] = DISPATCH_W

    def _bind(self, cur, frame: dict) -> None:
        cur["R"] = self.res
        cur["RT"] = self.rt_obj
        cur["g_frame"] = frame

    def encode(self, enc, spp: int, seed: int, chunk: int = 16, sample0: int | None = None) -> int:
        """Record ``spp`` samples a pixel into command encoder ``enc`` (chunks of ``chunk``); returns the count."""
        npix = self.width * self.height
        h = (npix + DISPATCH_W - 1) // DISPATCH_W
        s0 = self.samples if sample0 is None else sample0
        done = 0
        while done < spp:
            n = min(chunk, spp - done)
            with enc.begin_compute_pass() as pe:
                so = pe.bind_pipeline(self.kernel.pipeline)
                self._bind(spy.ShaderCursor(so), self._frame(s0 + done, n, seed))
                pe.dispatch([DISPATCH_W, h, 1])
            done += n
        return done

    def render(self, spp: int, seed: int = 0, chunk: int = 16, _image: bool = True) -> np.ndarray | None:
        """Adds ``spp`` samples per pixel and returns the running mean (h, w, 3) float32, row 0 at the top."""
        t0 = time.perf_counter()
        enc = self.dev.create_command_encoder()
        self.encode(enc, spp, seed, chunk)
        self.dev.submit_command_buffer(enc.finish())
        self.dev.wait()
        self.seconds += time.perf_counter() - t0
        self.samples += spp
        return self.image() if _image else None

    def image(self) -> np.ndarray:
        a = self.accum.to_numpy().view(np.float32).reshape(self.height, self.width, 4)[..., :3]
        return (a.astype(np.float64) / max(self.samples, 1)).astype(np.float32)


# -- the one off-screen "render a picture" call ---------------------------------------------------------------
_DEVICES: dict[str, spy.Device] = {}


def shared_device(api: str | None = None) -> tuple[str, spy.Device]:
    """The process's render device (made once; ``api`` None: Vulkan, else D3D12 on Windows). Headless: no window
    or surface is needed to render."""
    order = [api] if api else ["vulkan", "d3d12"]
    err = None
    for a in order:
        if a in _DEVICES:
            return a, _DEVICES[a]
        try:
            _DEVICES[a] = make_device(a)
            return a, _DEVICES[a]
        except Exception as e:  # noqa: BLE001  (no driver for this API: try the next)
            err = e
    raise RuntimeError(f"no GPU device for {order}: {err}")


def drop_device(api: str) -> None:
    """Forget a device (after a device-lost error): the next call makes a new one and re-uploads from the
    scene's own brick data, which the CPU side keeps (the GPU holds copies only)."""
    dev = _DEVICES.pop(api, None)
    if dev is not None:
        try:
            dev.close()
        except Exception:  # noqa: BLE001  (a lost device may not close cleanly)
            pass


def render_picture(scene, spp: int = 64, seed: int = 0, api: str | None = None, retries: int = 1,
                   **kw) -> np.ndarray:
    """Render ``scene`` off screen at its camera's size: (h, w, 3) float32 linear Rec.709, row 0 at the top.
    The single call behind thumbnails, playblasts, the glass stage and agent screenshots. A lost device (driver
    reset) is dropped and the frame rendered again on a new one, at most ``retries`` times."""
    for attempt in range(retries + 1):
        a, dev = shared_device(api)
        try:
            return SlangRenderer(scene, a, device=dev, **kw).render(spp, seed=seed)
        except RuntimeError:
            if attempt == retries:
                raise
            drop_device(a)
    raise AssertionError("unreachable")
