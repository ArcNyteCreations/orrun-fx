"""The Slang tracers through SlangPy: one rt.slang source compiled for Vulkan (SPIR-V), D3D12 (DXIL) or CUDA
(OptiX). Bricks and hair are procedural AABB primitives with intersection shaders on hardware BVHs (one BLAS
per brick store, a TLAS over the instances); triangles are hardware triangles. Two ways to drive the RT cores:
the RT pipeline (raygen / intersection / closest hit) and inline ray queries from a compute shader."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import slangpy as spy

HERE = Path(__file__).resolve().parent
SRC = HERE / "rt.slang"
DEVICE_TYPES = {"vulkan": spy.DeviceType.vulkan, "d3d12": spy.DeviceType.d3d12, "cuda": spy.DeviceType.cuda}
BUF = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
AS_IN = spy.BufferUsage.shader_resource | spy.BufferUsage.acceleration_structure_build_input
DISPATCH_W = 4096


def make_device(backend: str, cache: Path | None = None) -> spy.Device:
    opts = spy.SlangCompilerOptions()
    opts.include_paths = [HERE]
    kw = {}
    if cache is not None:
        kw["shader_cache_path"] = str(cache)
    return spy.Device(type=DEVICE_TYPES[backend], enable_debug_layers=False, enable_hot_reload=False,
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


def _tri_blas(device, vtx: np.ndarray, idx: np.ndarray):
    vb = device.create_buffer(usage=AS_IN, data=np.ascontiguousarray(vtx, np.float32))
    ib = device.create_buffer(usage=AS_IN, data=np.ascontiguousarray(idx, np.uint32).ravel())
    g = spy.AccelerationStructureBuildInputTriangles()
    g.flags = spy.AccelerationStructureGeometryFlags.opaque
    g.vertex_buffers = [spy.BufferOffsetPair(vb)]
    g.vertex_format = spy.Format.rgb32_float
    g.vertex_count = len(vtx)
    g.vertex_stride = 12
    g.index_buffer = ib
    g.index_format = spy.IndexFormat.uint32
    g.index_count = idx.size
    d = spy.AccelerationStructureBuildDesc()
    d.inputs = [g]
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.bottom_level), (vb, ib)


def _tlas(device, blases, mats, ids):
    il = device.create_acceleration_structure_instance_list(len(mats))
    for k, (m, blas, i) in enumerate(zip(mats, blases, ids)):
        il.write(k, {"transform": spy.float3x4(np.asarray(m, np.float32)), "instance_id": int(i),
                     "instance_mask": 0xFF, "instance_contribution_to_hit_group_index": 0,
                     "flags": spy.AccelerationStructureInstanceFlags.none, "acceleration_structure": blas.handle})
    d = spy.AccelerationStructureBuildDesc({"inputs": [il.build_input_instances()]})
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.top_level), il


class SlangTracer:
    """``mode``: "pipeline" (RT pipeline) or "query" (inline ray queries in compute)."""

    def __init__(self, scene, backend: str = "vulkan", mode: str = "pipeline", device=None, smooth: bool = True):
        from scenes import field_arrays

        self.name = f"slang-{backend}-{'rtp' if mode == 'pipeline' else 'rq'}"
        self.scene = scene
        self.mode = mode
        self.dev = device or make_device(backend)
        dev = self.dev
        self.keep = []
        self.binds = {}
        t0 = time.perf_counter()
        if scene.kind == "field":
            fa = field_arrays(scene.fields)
            blases = []
            for lo, hi in zip(fa["st_lo"], fa["st_hi"]):
                b, buf = _aabb_blas(dev, lo, hi)
                blases.append(b)
                self.keep.append(buf)
            st = np.zeros((len(fa["st_cell"]), 4), np.float32)
            st[:, 0] = fa["st_cell"]
            st[:, 1] = fa["st_base"].view(np.float32)
            self.binds.update(
                g_apron=dev.create_buffer(usage=BUF, data=fa["apron"]),
                g_blo=dev.create_buffer(usage=BUF, data=np.concatenate(
                    [fa["b_lo"], np.zeros((len(fa["b_lo"]), 1), np.float32)], 1)),
                g_nb=dev.create_buffer(usage=BUF, data=fa["b_nb"]),
                g_store=dev.create_buffer(usage=BUF, data=st.view(np.int32)),
                g_smooth=1 if smooth else 0,
            )
            self.tlas, il = _tlas(dev, [blases[s] for s in fa["inst_store"]], fa["inst_mat"], fa["inst_store"])
            self.keep += blases + [il]
            entry = ("is_field", "ch_field", "rq_field")
        elif scene.kind == "hair":
            c0, c1 = scene.cap0, scene.cap1
            ext = np.abs(c1[:, :3]) * c0[:, 3:4] + c1[:, 3:4]
            blas, buf = _aabb_blas(dev, c0[:, :3] - ext, c0[:, :3] + ext)
            self.keep += [blas, buf]
            self.binds.update(g_cap0=dev.create_buffer(usage=BUF, data=c0), g_cap1=dev.create_buffer(usage=BUF, data=c1))
            self.tlas, il = _tlas(dev, [blas], [np.eye(3, 4)], [0])
            self.keep.append(il)
            entry = ("is_capsule", "ch_capsule", "rq_capsule")
        else:
            blas, bufs = _tri_blas(dev, scene.vtx, scene.idx)
            self.keep += [blas, *bufs]
            v4 = np.concatenate([scene.vtx, np.zeros((len(scene.vtx), 1), np.float32)], 1)
            self.binds.update(g_vtx=dev.create_buffer(usage=BUF, data=v4),
                              g_idx=dev.create_buffer(usage=BUF, data=scene.idx.astype(np.uint32).ravel()))
            self.tlas, il = _tlas(dev, [blas], [np.eye(3, 4)], [0])
            self.keep.append(il)
            entry = (None, "ch_tri", "rq_tri")
        self.build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self._compile(entry)
        self.compile_s = time.perf_counter() - t0

    def _compile(self, entry):
        dev = self.dev
        isect, chit, rq = entry
        if self.mode == "pipeline":
            prog = dev.load_program("rt.slang", ["rg_main", "ms_main", chit] + ([isect] if isect else []))
            hg = spy.HitGroupDesc(hit_group_name="hg", closest_hit_entry_point=chit,
                                  intersection_entry_point=isect or "")
            self.pipe = dev.create_ray_tracing_pipeline(program=prog, hit_groups=[hg], max_recursion=1,
                                                        max_ray_payload_size=20, max_attribute_size=20)
            self.table = dev.create_shader_table(program=prog, ray_gen_entry_points=["rg_main"],
                                                 miss_entry_points=["ms_main"], hit_group_names=["hg"])
        else:
            prog = dev.load_program("rt.slang", [rq])
            self.kernel = dev.create_compute_kernel(prog)

    def upload(self, rays):
        dev = self.dev
        self.n = rays.n
        self.h = (rays.n + DISPATCH_W - 1) // DISPATCH_W
        self.org = dev.create_buffer(usage=BUF, data=rays.org)
        self.dir = dev.create_buffer(usage=BUF, data=rays.dir)
        self.out = dev.create_buffer(usage=BUF, element_count=rays.n, struct_size=16)
        self.hit = dev.create_buffer(usage=BUF, element_count=rays.n, struct_size=4)

    def _bind(self, cur):
        cur.g_tlas = self.tlas
        cur.g_org = self.org
        cur.g_dir = self.dir
        cur.g_out = self.out
        cur.g_hit = self.hit
        cur.g_n = self.n
        cur.g_width = DISPATCH_W
        for k, v in self.binds.items():
            cur[k] = v

    def trace(self):
        dev = self.dev
        enc = dev.create_command_encoder()
        if self.mode == "pipeline":
            with enc.begin_ray_tracing_pass() as pe:
                so = pe.bind_pipeline(self.pipe, self.table)
                self._bind(spy.ShaderCursor(so))
                pe.dispatch_rays(0, [DISPATCH_W, self.h, 1])
        else:
            with enc.begin_compute_pass() as pe:
                so = pe.bind_pipeline(self.kernel.pipeline)
                self._bind(spy.ShaderCursor(so))
                pe.dispatch([DISPATCH_W, self.h, 1])
        dev.submit_command_buffer(enc.finish())

    def sync(self):
        self.dev.wait()

    def result(self):
        out = self.out.to_numpy().view(np.float32).reshape(-1, 4)[: self.n]
        hit = self.hit.to_numpy().view(np.int32)[: self.n]
        return out.copy(), hit.copy()
