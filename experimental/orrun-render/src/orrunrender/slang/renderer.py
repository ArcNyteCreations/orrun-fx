# SPDX-License-Identifier: GPL-3.0-or-later
"""The FR1 path tracer core of Orrastra Render in Slang, driven through SlangPy: one source (pt.slang, field.slang,
principled.slang) for Vulkan and D3D12. ``SlangRenderer(scene, api).render(spp, seed)`` renders
scenes of field instances (and FR8 strands, FR9 posed bodies) under a sun and a constant sky, with the same sample
streams as the retired Warp renderer, whose frozen pictures the tests compare against.

Bricks: each store is one BLAS of its level-0 brick boxes (procedural AABBs), a TLAS holds the instances. Brick
lookups by coordinate (tile neighbours, the smooth normal's diagonal stencil, sharp-edge records) use the shared
brick page table of docs/BRICK_LAYOUT.md, built by ``orrunfx.unified.layout.build`` (one layout, every reader).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy

from .. import ground as GD
from .. import night
from . import ntc as NTC
from .backend import is_cpu_adapter

HERE = Path(__file__).resolve().parent
DEVICE_TYPES = {"vulkan": spy.DeviceType.vulkan, "d3d12": spy.DeviceType.d3d12}
BUF = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
AS_IN = spy.BufferUsage.shader_resource | spy.BufferUsage.acceleration_structure_build_input
DISPATCH_W = 4096
DISPATCHES_PER_SUBMIT = 1024  # most dispatches render() records in one command buffer
DISPATCH_BUDGET_S = 0.25  # longest GPU dispatch render() records (the Windows watchdog resets the GPU at 2 s)
NONE = np.uint32(0xFFFFFFFF)
MAX_LEVELS = 9  # StoreInfo.child_lo/hi hold levels 1..8

STORE_DT = np.dtype([("cell", "<f4"), ("base", "<i4"), ("levels", "<i4"), ("top_base", "<i4"), ("top0", "<i4", 4),
                     ("dims", "<i4", 4), ("pad", "<i4", 4)])
INST_DT = np.dtype([("store", "<i4"), ("mat", "<i4"), ("nax", "<i4"), ("eps", "<f4"), ("r", "<i4", 4),
                    ("t0", "<i4", 4), ("w2o", "<f4", (3, 4)), ("fx", "<i4", 4)])
PMAT_DT = np.dtype([(k, "<f4") for k in ("metallic", "roughness", "ior", "spec_level", "transmission", "coat_w",
                                         "coat_rough", "coat_ior", "sheen_w", "sheen_rough", "thin", "diff_rough",
                                         "aniso", "coat_aniso", "coat_dark", "tf_w", "tf_thick", "tf_ior", "disp_vd",
                                         "ax_x", "ax_y", "ax_z", "opbr", "opacity", "sig_r", "sig_g",
                                         "sig_b", "pad_m")])
assert STORE_DT.itemsize == 64 and INST_DT.itemsize == 112 and PMAT_DT.itemsize == 112


CACHE_SIZE = 1 << 30  # SlangPy's cap on the folder
CACHE_FULL = CACHE_SIZE // 2  # a folder past this is left for a new one, well before SlangPy starts to evict (70 %)


def shader_cache_dir() -> Path | None:
    """Where compiled shaders and pipelines are kept between runs (SlangPy's shader cache): ORRUN_SHADER_CACHE (a
    folder, or 0 for none), else the user's cache folder.

    SlangPy evicts by the time since the computer started, so after a restart a full cache throws out what was just
    compiled and keeps what nobody uses: Rendered then compiled its programs again, a minute and a half with the window
    stopped, at every start (2026-12-21). So a folder never gets full: the next one starts empty and older ones go."""
    env = os.environ.get("ORRUN_SHADER_CACHE")
    if env:
        return None if env == "0" else Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    root = base / "orrunrender"
    if root not in _CACHE_DIRS:
        _CACHE_DIRS[root] = _open_cache(root)
    return _CACHE_DIRS[root]


_CACHE_DIRS: dict[Path, Path] = {}  # chosen once a process: a folder that fills up meanwhile stays in use


def _open_cache(root: Path) -> Path:
    import shutil

    found = sorted((int(p.name[9:]), p) for p in root.glob("programs-*") if p.name[9:].isdigit())
    n, now = found[-1] if found else (1, root / "programs-1")
    try:
        full = sum(f.stat().st_size for f in now.rglob("*") if f.is_file()) > CACHE_FULL
    except OSError:
        full = False
    if full:
        now = root / f"programs-{n + 1}"
        for _, p in found:
            shutil.rmtree(p, ignore_errors=True)  # one another window has open stays until next time
    return now


def worker_env(**more: str) -> dict[str, str]:
    """The environment for a process of ours that renders or compiles: it uses the folder this one does, and so never
    moves on from (and removes) a folder that is in use here."""
    return dict(os.environ, ORRUN_SHADER_CACHE=str(shader_cache_dir() or 0), **more)


def graph_libs() -> list:
    """Where the textures and functions of looks made of nodes are (Orrastra's texlib.slang, pointlib.slang)."""
    import importlib.util

    spec = importlib.util.find_spec("orrunfx")
    return [] if spec is None or not spec.submodule_search_locations else [Path(next(iter(spec.submodule_search_locations))) / "simkit" / "shaders"]


def make_device(api: str, cache: Path | None = None, salt: int | None = None, luid=None) -> spy.Device:
    """``salt``: a number compiled into the program (cold-compile measurements: no cache can serve it).
    ``luid``: the adapter to use (backend.pick() chooses it); None: the driver's default."""
    opts = spy.SlangCompilerOptions()
    opts.include_paths = [HERE, *graph_libs()]
    if salt is None and os.environ.get("ORRUN_COLD_SALT"):  # the same for every process of a cold-start check
        salt = int(os.environ["ORRUN_COLD_SALT"])
    if salt is not None:
        opts.defines = {"COLD_SALT": str(int(salt))}
    if os.environ.get("ORRUN_SHADER_MODEL"):  # e.g. sm_6_6 (diagnostics)
        opts.shader_model = getattr(spy.ShaderModel, os.environ["ORRUN_SHADER_MODEL"])
    if os.environ.get("ORRUN_GPU_DUMP"):  # write the generated HLSL/SPIR-V next to this prefix (diagnostics)
        opts.dump_intermediates = True
        opts.dump_intermediates_prefix = os.environ["ORRUN_GPU_DUMP"]
    kw = {}
    if cache is not None:
        kw.update(shader_cache_path=str(cache), shader_cache_size=CACHE_SIZE)
    if luid:
        kw["adapter_luid"] = list(luid)
    debug = os.environ.get("ORRUN_GPU_DEBUG") == "1"  # driver validation layers (diagnostics)
    return spy.Device(type=DEVICE_TYPES[api], enable_debug_layers=debug, enable_hot_reload=False,
                      compiler_options=opts, **kw)


GROUND = 4  # added to the neural tier's mode in a program's link mode: the scene has ground surfaces (ground.slang)


def ntc_constants(dev, ntc_mode: int):
    """The module exporting a link mode: NTC_MODE of the neural texture tier's programs and, past ``GROUND``,
    FIELD_GROUND. None for mode 0 (texel tiles, no ground)."""
    if not ntc_mode:
        return None
    return dev.load_module_from_source(f"ntc_mode_{ntc_mode}", f"export static const int NTC_MODE = {ntc_mode % GROUND};\n"
                                       + ("export static const bool FIELD_GROUND = true;\n" if ntc_mode & GROUND else ""))


_ONE_MAKER = threading.RLock()


def _one_maker(make):
    """Two views can be made at once, each on a thread of its own (``SlangViewport.advance``): the second waits for the program
    the first is making. Made twice, one of the two would be dropped (see device_kernels)."""
    @functools.wraps(make)
    def one(*args, **kw):
        with _ONE_MAKER:
            return make(*args, **kw)
    return one


def link_program(dev, modules: list, entries: list, ntc_mode: int = 0):
    c = ntc_constants(dev, ntc_mode)
    return kept_program(dev, list(modules) + ([c] if c is not None else []), entries)


@_one_maker
def kept_program(dev, modules: list, entries: list):
    """The linked program of ``modules`` (entry points named in the first), one a device and kept until it closes (see
    device_kernels). A device refuses two modules of one name with different code, so the names tell programs apart."""
    made = device_kernels(dev)
    key = ("linked", tuple(m.name for m in modules), tuple(entries))
    if key not in made:
        made[key] = dev.link_program(modules, [modules[0].entry_point(e) for e in entries])
    return made[key]


KEPT_PIPELINES = 16  # a device's film pipelines: a session that edits node materials makes a new one at each change


def kept_pipeline(dev, prog, kind: str, make):
    """``make()`` for ``prog`` (a kept_program), or the one made before on this device: a second renderer with the same
    program has nothing left to compile. Only the last KEPT_PIPELINES stay; their programs always do."""
    made = device_kernels(dev).setdefault("pipelines", {})
    key = (id(prog), kind)  # (a kept program is never freed, so its id is its own)
    pipe = made.pop(key, None)
    made[key] = pipe = make() if pipe is None else pipe
    while len(made) > KEPT_PIPELINES:
        made.pop(next(iter(made)))
    return pipe


@_one_maker
def load_program(dev, file: str, entries: list, ntc_mode: int = 0):
    """A program that reads tiles, with the neural tier's mode linked in (the renderer and warm.py: the same
    program, so the caches hold for both)."""
    if not ntc_mode:
        made, key = device_kernels(dev), ("loaded", file, tuple(entries))
        if key not in made:
            made[key] = dev.load_program(file, entries)
        return made[key]
    return link_program(dev, [dev.load_module(file)], entries, ntc_mode)


# the real-time view's files, in the order every device loads them. Slang's hash of a program, SlangPy's cache key,
# depends on what was loaded before it: a window that loads pt.slang first misses what the helper (warm.py) kept, and
# translates the path tracer again, 5 s with the window stopped on the owner's PC (2026-12-21)
VIEW_FILES = ("rt.slang", "rt_update.slang", "pt.slang", "post.slang")

_KERNELS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # device -> {what: (program, kernel)}


@_one_maker
def device_kernels(dev) -> dict:
    """The programs and compute kernels kept for ``dev`` until it closes. Never drop a program earlier: SlangPy 0.43.1
    can crash in a later ``create_shader_object`` once one was freed on a device that lives on (access violation in
    ``rt_off`` when the view made its second renderer; film mode's crash in CI, issue 607). It seems to know a block's
    layout by its address, which a new program can get again: tests/test_program_lifetime.py."""
    made = _KERNELS.get(dev)
    if made is None:
        made = _KERNELS[dev] = {}
        dev.register_device_close_callback(lambda _dev, made=made: made.clear())  # a program keeps its device alive
    return made


@_one_maker
def load_view_files(dev) -> None:
    """Read the real-time view's files, once a device. Half a second in which nothing else can use the device: an app does it on
    a thread while it starts, before it has a window to draw."""
    made = device_kernels(dev)
    if VIEW_FILES not in made:
        made[VIEW_FILES] = [dev.load_module(f) for f in VIEW_FILES]


@_one_maker
def shared_kernel(dev, file: str, entries: list, ntc_mode: int = 0, switches: dict[str, bool] | None = None):
    """(program, compute kernel) of ``load_program``, made once a device: a second renderer on it (a changed light or
    shot in the app's Rendered view) binds the pipeline the first one made. A kernel of its own would have the driver
    compile it again, a minute for the path tracer, with the window stopped. ``switches``: pt.slang's link-time
    switches (``SlangRenderer.still_switches``); each set of them is a program of its own."""
    load_view_files(dev)
    made = device_kernels(dev)
    key = (file, tuple(entries), int(ntc_mode)) + ((tuple(switches.items()),) if switches else ())
    if key not in made:
        if switches:
            mod = dev.load_module_from_source(
                "pt_still_" + "".join(str(int(v)) for v in switches.values()),
                "".join(f"export static const bool {k} = {'true' if v else 'false'};\n" for k, v in switches.items()))
            prog = link_program(dev, [dev.load_module(file), mod], list(entries), ntc_mode)
        else:
            prog = load_program(dev, file, list(entries), ntc_mode)
        made[key] = (prog, dev.create_compute_kernel(prog))
    return made[key]


def ground_textures(dev, ca: list, nr: list) -> tuple:
    """(colour + height array, normal + roughness array, sampler) of the materials' mip chains."""
    out = []
    for chains, fmt in ((ca, spy.Format.rgba8_unorm_srgb), (nr, spy.Format.rgba8_unorm)):
        n = chains[0][0].shape[0]
        t = dev.create_texture(type=spy.TextureType.texture_2d_array, format=fmt, width=n, height=n,
                               array_length=len(chains), mip_count=len(chains[0]),
                               usage=spy.TextureUsage.shader_resource | spy.TextureUsage.copy_destination)
        for layer, mips in enumerate(chains):
            for m, a in enumerate(mips):
                t.copy_from_numpy(np.ascontiguousarray(a), layer=layer, mip=m)
        out.append(t)
    f = spy.TextureFilteringMode.linear
    w = spy.TextureAddressingMode.wrap
    return (*out, dev.create_sampler(min_filter=f, mag_filter=f, mip_filter=f, address_u=w, address_v=w))


def drain(steps, stop=lambda: False):
    """Runs work that comes in steps (``SlangViewport.advance``) to its end, and gives what it returns. Between two steps it can
    end early: when ``stop()`` says so."""
    try:
        while not stop():
            next(steps)
    except StopIteration as e:
        return e.value


UPLOAD = 16 << 20  # bytes sent to the GPU in one step: whatever draws waits that long for the device


def upload_steps(dev, a: np.ndarray):
    """A buffer holding ``a``, in steps: a painted person is gigabytes, too much for a window to stand still for."""
    raw = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    if raw.nbytes <= UPLOAD:
        return dev.create_buffer(usage=BUF, data=raw)
    buf = dev.create_buffer(usage=BUF, size=raw.nbytes)
    for at in range(0, raw.nbytes, UPLOAD):
        yield
        enc = dev.create_command_encoder()
        enc.upload_buffer_data(buf, at, raw[at:at + UPLOAD])
        dev.submit_command_buffer(enc.finish())
    return buf


def _build(device, desc, kind):
    sizes = device.get_acceleration_structure_sizes(desc)
    scratch = device.create_buffer(size=max(sizes.scratch_size, 256), usage=spy.BufferUsage.unordered_access)
    # (lavapipe reads a triangle's node as long as a box's, 56 bytes: past the end, and into no memory, when the last one ends a page)
    acc = device.create_acceleration_structure(kind=kind, size=sizes.acceleration_structure_size + 64)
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


MASK_PLAIN, MASK_SHELL = 0x01, 0x02  # field.slang: instances placed by matrix / carried by a shell (FR9)
TRI_ID = 0xFFFFF  # TLAS entries of the mesh / lamp triangle BLASes (world space, never a field instance)


def _tlas(device, blases, mats, mask=0xFF):
    """``mask``: one instance mask for all, or one per instance."""
    masks = list(mask) if hasattr(mask, "__len__") else [mask] * len(mats)
    if len(mats) > 2000:
        return _tlas_many(device, blases, np.asarray(mats, np.float32).reshape(-1, 3, 4), np.asarray(masks, np.uint32))
    il = device.create_acceleration_structure_instance_list(len(mats))
    for k, (m, blas) in enumerate(zip(mats, blases)):
        il.write(k, {"transform": spy.float3x4(np.asarray(m, np.float32)), "instance_id": k,
                     "instance_mask": int(masks[k]), "instance_contribution_to_hit_group_index": 0,
                     "flags": spy.AccelerationStructureInstanceFlags.none, "acceleration_structure": blas.handle})
    d = spy.AccelerationStructureBuildDesc({"inputs": [il.build_input_instances()]})
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.top_level), il


class _Rows:
    """An instance list with millions of rows: ``write`` changes one of its first rows, as the driver's own list does."""

    def __init__(self, device, small, buf, rows):
        self._dev, self._small, self._buf, self._rows = device, small, buf, rows

    def write(self, j: int, d: dict) -> None:
        self._rows[j, :12] = np.asarray(d["transform"].to_numpy(), np.float32).reshape(12).view(np.uint32)
        self._buf.copy_from_numpy(self._rows)

    def build_input_instances(self):
        return self._small


def _tlas_many(device, blases, mats: np.ndarray, masks: np.ndarray, own=None):
    """As ``_tlas`` for up to millions of instances: each BLAS's record is written once by the driver's own packing, then
    copied and its matrix, id and mask filled in with numpy (VkAccelerationStructureInstanceKHR, 64 bytes)."""
    ids = np.fromiter((id(b) for b in blases), np.int64, len(blases))
    _, first, which = np.unique(ids, return_index=True, return_inverse=True)
    il = device.create_acceleration_structure_instance_list(len(first))
    for j, k in enumerate(first):
        il.write(j, tlas_instance(np.eye(4)[:3], 0, 0, blases[k], 0xFF))
    small = il.build_input_instances()
    size = int(il.instance_stride)
    if size != 64:
        raise RuntimeError(f"this device packs instances in {size} bytes, not 64")
    back = device.create_buffer(size=size * len(first), usage=spy.BufferUsage.copy_destination, memory_type=spy.MemoryType.read_back)
    enc = device.create_command_encoder()
    enc.copy_buffer(back, 0, il.buffer(), 0, size * len(first))
    device.submit_command_buffer(enc.finish())
    device.wait()
    rows = np.frombuffer(back.to_numpy().tobytes(), np.uint32).reshape(len(first), 16)[which].copy()
    n = len(rows)
    rows[:, :12] = np.ascontiguousarray(mats, np.float32).reshape(n, 12).view(np.uint32)
    rows[:, 12] = (np.asarray(np.arange(n) if own is None else own).astype(np.uint32) & 0xFFFFFF) | (masks.astype(np.uint32) << 24)
    buf = device.create_buffer(usage=AS_IN, data=rows)
    small.instance_buffer = spy.BufferOffsetPair(buf)
    small.instance_count = n
    small.instance_stride = 64
    d = spy.AccelerationStructureBuildDesc({"inputs": [small]})
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.top_level), buf if own is None else _Rows(device, small, buf, rows)


def _tlas_entries(device, entries, mats):
    """TLAS of (instance, level, blas, mask) entries at ``mats``; the instance id carries instance | level << 20."""
    if len(entries) > 2000:
        return _tlas_many(device, [e[2] for e in entries], np.asarray(mats, np.float32).reshape(-1, 3, 4),
                          np.array([e[3] for e in entries], np.uint32), np.array([e[0] | e[1] << 20 for e in entries], np.uint32))
    il = device.create_acceleration_structure_instance_list(max(len(entries), 1))
    for j, (k, lvl, blas, mask) in enumerate(entries):
        il.write(j, tlas_instance(mats[j], k, lvl, blas, mask))
    d = spy.AccelerationStructureBuildDesc({"inputs": [il.build_input_instances()]})
    d.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
    return _build(device, d, spy.AccelerationStructureKind.top_level), il


def tlas_instance(m, k: int, lvl: int, blas, mask: int) -> dict:
    return {"transform": spy.float3x4(np.asarray(m, np.float32)), "instance_id": int(k) | (int(lvl) << 20),
            "instance_mask": int(mask), "instance_contribution_to_hit_group_index": 0,
            "flags": spy.AccelerationStructureInstanceFlags.none, "acceleration_structure": blas.handle}


def strand_arrays(strands_list, shutter: float = 0.0) -> tuple[dict, np.ndarray, np.ndarray, int]:
    """FR8: the scene's strands as round-cone pieces (strands.tessellate, as StrandUpload): the shader arrays,
    the pieces' boxes (lo, hi) and the piece count (0: one dummy piece, never traced). ``shutter`` > 0: strands
    with ``points_prev`` / ``points_next`` get their pieces' ends at the shutter's keys (g_st_mo; g_st_ta w = the
    piece's row + 1) and boxes swept over them (motion blur, film mode)."""
    from orrunrender import hair as H
    from orrunrender import motion as M
    from orrunrender import strands as S

    parts = [S.tessellate(st) for st in strands_list]
    mo_rows, mo_flag, mo_lo, mo_hi = [], [], [], []
    for st, pc in zip(strands_list, parts):
        flag = np.zeros(len(pc.pa))
        pv, nx = getattr(st, "points_prev", None), getattr(st, "points_next", None)
        keys = M.vertex_keys(st.points, pv, nx, shutter)
        if keys is not None:
            k = S.span_pieces(st)
            kp = [S.tessellate(dataclasses.replace(st, points=keys[j], points_prev=None, points_next=None), k=k)
                  for j in range(M.KEYS)]
            row = sum(len(r) for r in mo_rows) // (2 * M.KEYS)
            ends = np.stack([np.stack([p.pa, p.pb], 1) for p in kp], 1)  # (pieces, KEYS, 2, 3)
            mo_rows.append(np.pad(ends, ((0, 0), (0, 0), (0, 0), (0, 1))).reshape(-1, 4))
            flag = row + 1 + np.arange(len(pc.pa))
            r = np.maximum(pc.ra, pc.rb)[:, None]
            mo_lo.append(ends.reshape(len(pc.pa), -1, 3).min(1) - r)
            mo_hi.append(ends.reshape(len(pc.pa), -1, 3).max(1) + r)
        else:
            mo_lo.append(None)
            mo_hi.append(None)
        mo_flag.append(flag)
    n = sum(len(p) for p in parts)
    f4 = np.float32
    if n:
        base = np.cumsum([0] + [len(st) for st in strands_list[:-1]])
        cat = {k: np.concatenate([getattr(p, k) for p in parts]) for k in ("pa", "pb", "ra", "rb", "ta", "tb")}
        curve = np.concatenate([p.curve + b for p, b in zip(parts, base, strict=True)])
        hair = np.concatenate([st.hair for st in strands_list])
    else:
        z = np.zeros((1, 3))
        cat = {"pa": z, "pb": z, "ra": np.ones(1), "rb": np.ones(1), "ta": z, "tb": z}
        curve = np.zeros(1, np.int64)
        hair = np.asarray([S.DEFAULT_HAIR], np.float64)

    def v4(a, w):
        out = np.zeros((len(a), 4), f4)
        out[:, :3] = a
        out[:, 3] = w
        return out

    sig = H.sigma_rgb(hair)
    pig = H.pigments(hair)
    flags = np.concatenate(mo_flag) if n else np.zeros(1)
    arrays = {
        "g_st_a": v4(cat["pa"], cat["ra"]), "g_st_b": v4(cat["pb"], cat["rb"]),
        "g_st_ta": v4(cat["ta"], flags), "g_st_tb": v4(cat["tb"], 0.0),
        "g_st_mo": (np.ascontiguousarray(np.concatenate(mo_rows), f4) if mo_rows else np.zeros((1, 4), f4)),
        "g_st_curve": curve.astype(np.int32),
        "g_st_hair": np.column_stack([sig, hair[:, 2]]).astype(f4),
        "g_st_hair2": np.column_stack([pig, hair[:, 4], np.zeros(len(hair))]).astype(f4),
        "g_hair_e": np.ascontiguousarray(H.energy_table(), f4).ravel(),
    }
    lo = np.minimum(cat["pa"] - cat["ra"][:, None], cat["pb"] - cat["rb"][:, None])
    hi = np.maximum(cat["pa"] + cat["ra"][:, None], cat["pb"] + cat["rb"][:, None])
    if mo_rows:  # moving pieces: their boxes over every key
        off = 0
        for pc, a_lo, a_hi in zip(parts, mo_lo, mo_hi):
            if a_lo is not None:
                lo[off:off + len(pc.pa)] = np.minimum(lo[off:off + len(pc.pa)], a_lo)
                hi[off:off + len(pc.pa)] = np.maximum(hi[off:off + len(pc.pa)], a_hi)
            off += len(pc.pa)
    return arrays, lo, hi, n


def page_table(bs):
    """The brick index of one store (docs/BRICK_LAYOUT.md) from its level coords and level-0 edge cells."""
    from orrunfx.unified.layout import build

    coords = [np.ascontiguousarray(lv.coord, np.int64) for lv in bs.levels]
    top = coords[-1]
    top0 = top.min(0) if len(top) else np.zeros(3, np.int64)
    dims = (top.max(0) - top0 + 1) if len(top) else np.ones(3, np.int64)
    ec = np.asarray(getattr(bs.levels[0], "edge_cell", np.zeros(0)), np.int64)
    try:
        return build(coords, top0, dims, ec), len(coords)
    except ValueError:
        # a stand-in store whose coarser levels don't cover every brick (FR0's from_sdf keeps bricks by its own
        # rule): index level 0 alone, a one-level store under the same layout
        c0 = coords[0]
        t0 = c0.min(0)
        return build([c0], t0, c0.max(0) - t0 + 1, ec), 1


@dataclass
class RenderStats:
    samples: int
    seconds: float
    device: str

    @property
    def samples_per_second(self) -> float:
        return self.samples / self.seconds if self.seconds > 0 else 0.0


def _thin(m) -> bool:
    """A thin-walled transmissive Principled material (OpenPBR thin_walled: a glass pane)."""
    b = m.bsdf
    return b is not None and bool(b.thin_walled) and b.transmission_weight > 0


def core_scene(scene):
    """``scene`` cut to what the real-time core draws, for the moving view of a whole shot: volumes and splats
    left out, hero instances drawn as plain ones, field surfaces that glow drawn unlit. Returns (scene, notes):
    the notes name what was cut (film mode draws all of it). The scene itself is not changed."""
    import copy
    from dataclasses import replace

    from ..scene import Material, Mesh

    sc = copy.copy(scene)
    notes = []
    if sc.volumes:
        sc.volumes = []
        notes.append("smoke and fire: in the still view's film preview only")
    if sc.gaussians is not None and len(sc.gaussians):
        sc.gaussians = None
        notes.append("splats: not drawn (import/export only)")
    if any(int(getattr(f, "priority", 0)) > 0 for f in sc.fields):
        sc.fields = [replace(f, priority=0) if int(getattr(f, "priority", 0)) > 0 else f for f in sc.fields]
        notes.append("hero instances: drawn plain while the view moves")
    glow = {f.material for f in sc.fields if sc.materials[f.material].is_emissive}
    if glow:
        # unlit copies: a glowing material that meshes share stays lit on the meshes
        unlit = {m: len(sc.materials) + i for i, m in enumerate(sorted(glow))}
        mats = list(sc.materials) + [replace(sc.materials[m], emission=(0.0, 0.0, 0.0)) for m in sorted(glow)]
        sc.materials = mats
        sc.fields = [replace(f, material=unlit[f.material]) if f.material in unlit else f for f in sc.fields]
        notes.append("glowing field surfaces: unlit while the view moves")
    if any(m.moving is not None for m in sc.meshes):  # cards with holes in a picture: cut out
        sc.materials, meshes = list(sc.materials), []
        for m in sc.meshes:
            if m.moving is None:
                meshes.append(m)
            for corners, colour in m.moving or ():
                meshes.append(Mesh(m.name, corners.reshape(-1, 3), np.arange(3 * len(corners)).reshape(-1, 3), len(sc.materials)))
                sc.materials.append(Material(albedo=colour))
        sc.meshes = meshes
    if any(m.seen is not None for m in sc.meshes):  # no graphs here: things that share one differ by their colour as a whole
        mats, own = list(sc.materials), {}
        for m in sc.meshes:
            if m.seen is not None and (key := (m.material, *np.round(m.seen, 2).tolist())) not in own:
                own[key] = len(mats)
                mats.append(replace(sc.materials[m.material], albedo=key[1:]))
        sc.materials = mats
        sc.meshes = [m if m.seen is None else replace(m, material=own[(m.material, *np.round(m.seen, 2).tolist())]) for m in sc.meshes]
    return sc, notes


def _with_fields(scene, fields):
    import copy

    sc = copy.copy(scene)
    sc.fields = list(fields)
    return sc


def _same(a, b) -> bool:
    """Equal scene data: the same object, equal arrays, or dataclasses, lists and dicts of such."""
    import dataclasses

    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if dataclasses.is_dataclass(a):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
                   if f.init)  # (the others are worked out from these, some only once a picture is drawn: BrickSet._aprons)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    return bool(a == b)


def _same_but_tiles(a, b) -> bool:
    """Two scenes with the same everything except the cameras and what is in the fields' brick stores."""
    import dataclasses

    skip = ("camera", "camera_prev", "camera_next", "fields")
    if any(not _same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a) if f.name not in skip):
        return False
    return len(a.fields) == len(b.fields) and all(
        all(_same(getattr(x, f.name), getattr(y, f.name)) for f in dataclasses.fields(x) if f.name != "bricks")
        for x, y in zip(a.fields, b.fields, strict=True))


QUICK_R = 8  # side of the tiles a renderer keeps room for beside its own (``room``)


def _same_layout(a, b) -> bool:
    """Two brick stores with the same shape and the same bricks and facings that have tiles."""
    return (all(_same(getattr(a, k), getattr(b, k)) for k in ("cell", "origin", "band", "top_box", "recipe_singular",
                                                              "recipe_creases", "ground"))
            and len(a.levels) == len(b.levels)
            and all(_same(getattr(x, k), getattr(y, k)) for x, y in zip(a.levels, b.levels, strict=True)
                    for k in ("coord", "sdf", "edge_cell", "edge_planes", "facing", "tile_first")))


def _is_quick(a, b) -> bool:
    """Whether ``b``'s tiles are ``QUICK_R`` a side where ``a``'s, of the same store, are finer."""
    both = [n for n in b.channels if n in a.channels]
    return (any(a.channels[n].r != b.channels[n].r for n in both)
            and all(b.channels[n].r == QUICK_R for n in b.channels) and _same_layout(a, b))


def _changed_tiles(a, b, undrawn=()) -> dict | None:
    """{channel: numbers of the level-0 tiles that differ} between two brick stores of the same shape and tile
    layout; None when the shape, the layout or the channels differ. ``undrawn``: channels that don't count."""
    from orrunrender import field_layout as G

    if a is b:
        return {}
    if a.channels.keys() - undrawn != b.channels.keys() - undrawn or not _same_layout(a, b):
        return None
    x, y = a.levels[0], b.levels[0]
    out = {}
    for name in a.channels:
        if name in undrawn:
            continue
        if not _same(a.channels[name], b.channels[name]) or (name in x.tiles) != (name in y.tiles):
            return None
        if name not in x.tiles or x.tiles[name] is y.tiles[name]:
            continue
        p, q = (np.asarray(lv.tiles[name]) for lv in (x, y))
        if p.shape != q.shape or p.dtype != q.dtype or not x.ntiles:
            return None
        ti = np.nonzero((p.reshape(x.ntiles, -1) != q.reshape(x.ntiles, -1)).any(1))[0]
        if not len(ti):
            continue
        if name in G.RECIPE_CH or name in ("skin_epi", "skin_derm"):
            return None  # relief bounds and the skin walk are made from these: not only texels
        if name in G.CHANNELS or name in G.FCHANNELS:
            out[name] = ti
    return out


def _tile_bytes(bs, name: str, ti: np.ndarray) -> tuple[str, np.ndarray]:
    """(scene buffer, bytes (tiles, bytes a tile)) of tiles ``ti`` of a channel, as the scene's packing writes them."""
    from orrunrender import field_layout as G
    from orrunrender import field_tiles as FT

    ch, lv = bs.channels[name], bs.levels[0]
    data = np.asarray(lv.tiles[name])
    data = data.reshape(lv.ntiles, -1, *data.shape[1:])[ti].reshape(-1, *data.shape[1:])
    v = np.asarray(FT.decode(ch, data, len(ti)), np.float64)
    v = v.reshape(-1, v.shape[-1])
    if name == "colour":
        out = np.full((len(v), 4), 255, np.uint8)
        out[:, :3] = np.clip(np.rint(v[:, :3]), 0, 255)
        buf = "g_tex_col"
    elif name == "roughmetal":
        buf, out = "g_tex_rm", (v[:, :2] / 255.0).astype(np.float16)
    elif name == "occlusion":
        buf, out = "g_tex_ao", (v[:, :1] / 255.0).astype(np.float16)
    elif name == "normal":
        buf, out = "g_tex_nrm", (v[:, :2] / 127.5 - 1.0).astype(np.float16)
    else:
        assert name in G.FCHANNELS
        f3 = np.zeros((len(v), 3))
        f3[:, :min(v.shape[1], 3)] = v[:, :3]
        buf, out = "g_tex_f3", f3.astype(np.float16)
    return buf, np.ascontiguousarray(out).reshape(-1).view(np.uint8).reshape(len(ti), -1)


class SlangRenderer:
    """``api``: "vulkan" or "d3d12". Accepts scenes of field instances, materials (Lambert or Principled, no
    emission or subsurface), one optional sun and the constant environment."""

    # past this many level-0 bricks the 9^3 float corners BrickSet.apron works out are dropped once they are packed
    # (about 1.5 GB of them at this count); under it they stay, so the next renderer of the same shapes starts sooner
    KEEP_APRONS = 150_000

    def __init__(self, scene, api: str = "vulkan", device=None, field_normals: str = "smooth",
                 field_seam: float | None = None, field_ao: bool = False, field_filter: str | None = None,
                 field_lod: bool = False, field_lod_px: float = 1.0, textures: str = "full",
                 texture_budget: int | None = None, ntc_settings=None, log=lambda _s: None, still: bool = False,
                 room: bool = False, start: bool = True):
        """``start``: False only packs the scene, which needs no GPU and may be done on any thread (unless ``textures`` is
        "neural"): ``drain(r.start_steps())`` then makes it ready to draw. ``room``: keep room for every store's tiles at ``QUICK_R`` texels a side too, so that ``retile`` can show a
        coarser picture of the paint at once and go back to the fine tiles (1/16 more texels for 32 a side).
        ``textures``: the surface tiles' memory tier. "full" (the default): texel tiles, 14 bytes a texel.
        "neural": every store's colour, roughness/metal, occlusion and normal tiles as neural texture compression
        (ntc.py; ~0.9 bytes a texel), baked now where the cache has no model (minutes a store). "auto": full unless
        the texel tiles pass ``texture_budget`` bytes (default ``ORRUN_TEXTURE_BUDGET_MB``, else 2048 MB); then the
        largest stores that have a cached neural model go neural until under it. Stores still over it without a
        model are listed in ``ntc_wanted`` (the app bakes them in the background, ntc.model_for).

        ``still``: this renderer only ever draws ``scene`` as given, off screen, so its program leaves out what the
        scene has none of (still_switches). The picture is the same; the driver compiles far less."""
        from orrunrender import field as F
        from orrunrender import field_layout as G
        from orrunrender import field_tiles as FT
        from orrunrender import principled as P
        from orrunrender.lights import SOBOL_DIRECTIONS

        self._check(scene)
        self.scene_in, self._field_in = scene, list(scene.fields)  # as given, for retile()
        self._fine_in = list(scene.fields)  # whose tiles are in the stores' own place (``_field_in``: what is drawn)
        self.room, self._retiles = bool(room), 0
        self._fr6: tuple | None = None  # the instances' float channels: (sides, first texels), as uploaded
        self._room_at: dict[int, dict[str, int]] = {}  # store -> channel -> where its QUICK_R tiles go (texels)
        self._still = still
        if not hasattr(self, "_geo"):  # FilmRenderer converted its scene already
            self._geo = scene.with_lamp_geometry()  # point/spot/area lamps as one-sided emissive meshes
            scene = self._geo.scene
        if textures not in ("full", "neural", "auto"):
            raise ValueError(f"textures={textures!r}: one of full, neural, auto")
        if textures == "neural" and not self._ntc_allowed():
            raise ValueError(f"{type(self).__name__}: no neural texture tier here ({self._ntc_allowed.__doc__})")
        self.api = api
        self.scene = scene
        self.timings: dict[str, float] = {}
        t_dev = time.perf_counter()
        self._own_dev = device is None  # a device made here is closed with the renderer (close() / garbage)
        self.dev = device or make_device(api)
        self.timings["device_s"] = time.perf_counter() - t_dev
        self.keep: list = []
        cam = scene.camera
        self.width, self.height = int(cam.width), int(cam.height)

        # -- neural texture tier (ntc.py): which stores' tiles go neural -------------------------------------------
        t0 = time.perf_counter()
        self.ntc_models, self.ntc_wanted = self._ntc_pick(scene, textures, texture_budget, ntc_settings, log)
        self.timings["ntc_s"] = time.perf_counter() - t0

        # -- bricks, page tables, tiles (host side: numpy packing, then upload) ----------------------------------
        t0 = time.perf_counter()
        stores: dict[int, int] = {}
        gd_of: dict[int, object] = {}  # each store's ground surface
        st_child: list = []
        st_rows, apr_all, lo_all, nb_all, bc_all = [], [], [], [], []
        ix_top, ix_child, ix_slot, ix_bits, ix_first = [], [], [], [], []
        eh_all, ep_all, mask_all, tf_all = [], [], [], []
        tex = {name: [] for name in G.CHANNELS}
        tex_n = dict.fromkeys(G.CHANNELS, 0)
        st_r, st_t0, st_boxes = {}, {}, []
        st_levels: list[int] = []
        rows = top_n = child_rows = slots = n_edges = 0
        every = {id(i.bricks): i.bricks for i in scene.fields}.values()
        many = sum(len(b.levels[0]) for b in every) > self.KEEP_APRONS
        for inst in scene.fields:
            bs = inst.bricks
            if id(bs) in stores:
                continue
            si = len(st_rows)
            stores[id(bs)] = si
            gd_of[id(bs)] = bs.ground
            if bs.ground is not None and len(bs.ground.weights) != len(bs.levels[0]):
                raise ValueError("a store's ground weights don't match its bricks")
            c = bs.cell_at(0)
            lv = bs.levels[0]
            n = len(lv)
            blo = bs.origin + lv.coord * (F.BRICK * c)
            a = bs.apron(0)
            apr_all.append((np.ascontiguousarray(a.transpose(0, 3, 2, 1)).reshape(n, -1) / c).astype(np.float16))
            a = None
            if many:  # 6 KB a brick: a scene of hundreds of shapes held gigabytes of them until it was closed
                bs._aprons.clear()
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
                if id(bs) in self.ntc_models:  # neural tier: no texels in VRAM (field.slang ntc_read)
                    continue
                tex[name].append(FT.texels(bs, name, 0))
                tex_n[name] += lv.ntiles * ch.r * ch.r
                if self.room and ch.r > QUICK_R:
                    self._room_at.setdefault(si, {})[name] = tex_n[name]
                    tex[name].append(np.zeros((lv.ntiles * QUICK_R**2, tex[name][-1].shape[-1])))
                    tex_n[name] += lv.ntiles * QUICK_R**2
            st_r[si], st_t0[si] = rs, t0s
            rows += n
        # where each store's tiles of a channel start (texels) and their side, for retile()
        self._tile_at = {si: {c: (st_r[si][k], st_t0[si][k]) for k, c in enumerate(G.CHANNELS) if st_r[si][k]} for si in st_r}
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
        gd_order = [k for k in stores if gd_of[k] is not None]
        insts = np.zeros(len(scene.fields), INST_DT)
        ntc_order = list(self.ntc_models)
        mats = []
        for k, inst in enumerate(scene.fields):
            # FR8: fine stores leave their surface at 0.05 of their smallest world cell (field_layout.EPS_CELLS)
            wcell = inst.bricks.cell_at(0) * float(np.linalg.svd(np.asarray(inst.matrix)[:3, :3], compute_uv=False).min())
            insts[k]["eps"] = min(G.EPS_MAX, G.EPS_CELLS * wcell)
            si = stores[id(inst.bricks)]
            m = np.eye(4)
            m[:3, :] = inst.matrix
            mats.append(m[:3, :])
            insts[k]["store"], insts[k]["mat"] = si, inst.material
            insts[k]["fx"][0] = k
            if id(inst.bricks) in self.ntc_models:
                insts[k]["fx"][1] = ntc_order.index(id(inst.bricks)) + 1
            if id(inst.bricks) in gd_order:
                insts[k]["fx"][3] = gd_order.index(id(inst.bricks)) + 1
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
            "g_store": np.array(st_rows, STORE_DT) if st_rows else np.zeros(1, STORE_DT),
            "g_lv_base": lv_base.ravel(),
            "g_inst_box": inst_box,
            "g_inst": insts if len(insts) else np.zeros(1, INST_DT),
            "g_inst_mo": np.zeros((5, 4), np.float32),  # motion blur keys (film mode: FilmRenderer._motion)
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
            **NTC.pack([self.ntc_models[k] for k in ntc_order]),
        }
        gd = GD.pack([gd_of[k] for k in gd_order], [int(st_rows[stores[k]]["base"]) for k in gd_order])
        ground = gd.pop("textures"), gd.pop("res")  # (start_steps loads them)
        arrays.update(gd)
        # materials
        ms = scene.materials
        alb = np.zeros((len(ms), 4), np.float32)
        alb[:, :3] = [m.albedo for m in ms]
        pidx = np.full(len(ms), -1, np.int32)
        pms, opac = [], []
        for i, m in enumerate(ms):
            if m.bsdf is not None:
                pidx[i] = len(pms)
                pms.append(m.bsdf)
                opac.append(float(getattr(m, "opacity", 1.0)))
        pm = np.zeros(max(len(pms), 1), PMAT_DT)
        pm["opacity"] = 1.0
        for i, b in enumerate(pms):
            pm[i]["opacity"] = opac[i]
            for k, v in zip(PMAT_DT.names[:10], b.scalars()):
                pm[i][k] = v
            pm[i]["thin"] = float(getattr(b, "thin_walled", False))
            for k, v in zip(PMAT_DT.names[11:23], b.extra()):
                pm[i][k] = v
            pm[i]["sig_r"], pm[i]["sig_g"], pm[i]["sig_b"] = getattr(b, "absorption", (0.0, 0.0, 0.0))
        tints = {}
        for name, key in (("g_p_spec", "specular_tint"), ("g_p_coat", "coat_tint"), ("g_p_sheen", "sheen_tint")):
            t = np.array([getattr(b, key) for b in pms] or [(1.0, 1.0, 1.0)], np.float64)
            tints[name] = np.concatenate([t, t.mean(1, keepdims=True)], 1).astype(np.float32)
        tab = P.tables()
        assert len(tab) == 134176 + 3072, "principled table layout changed: update principled.slang OFF_*"
        self.pmats = pm  # (film.py prin_lobes: the Principled lobes the scene's materials use)
        arrays.update(g_mat_albedo=alb, g_mat_pidx=pidx, g_pmats=pm, g_ptab=tab.astype(np.float32),
                      g_sobol=np.asarray(SOBOL_DIRECTIONS, np.uint32), **tints)
        self.stores = stores
        st_arr, st_lo, st_hi, self.n_pieces = strand_arrays(list(getattr(scene, "strands", [])),
                                                             self._strand_shutter(scene))
        arrays.update(st_arr)
        arrays.update(self._shell_arrays(scene))
        self._extra(scene, arrays, stores)
        sky = getattr(scene, "sky", None)  # the world (res.slang sky_rgb): a gradient, or the constant environment
        if getattr(scene, "env_map", None) is not None:
            sky = None  # an HDRI: only film mode samples it; this core sees its average (scene.environment)
        arrays["g_sky"] = sky.rows() if sky is not None else np.zeros((4, 4), np.float32)
        self.timings["pack_s"] = time.perf_counter() - t0
        self.nbytes = int(sum(a.nbytes for a in arrays.values()))
        self.np_store = arrays["g_store"]
        # what start_steps puts on the GPU
        self._packed = (arrays, ground, st_boxes, mats, lv_boxes, st_lo, st_hi)
        self._field_flags = {"g_lod": int(bool(field_lod) and bool(lv_boxes)), "g_lod_px": float(field_lod_px),
                             "g_smooth": 1 if field_normals == "smooth" else 0,
                             "g_seam": float(G.SEAM if field_seam is None else field_seam),
                             "g_ao": 1 if field_ao else 0,
                             "g_filt": G.FILTERS[field_filter or G.FILTER]}
        if start:
            drain(self.start_steps())

    def start_steps(self):
        """The GPU's part of making this renderer, once, in steps (``drain``) on the thread that draws."""
        (arrays, ground, st_boxes, mats, lv_boxes, st_lo, st_hi), self._packed = self._packed, None
        dev, scene, stores = self.dev, self.scene, self.stores
        self.ntc_mode = ((NTC.mode_for(dev) if self.ntc_models else 0)
                         + (GROUND if any(f.bricks.ground is not None for f in scene.fields) else 0))
        self._ground_textures(*ground)
        t0 = time.perf_counter()
        self.bufs = {}
        for k in list(arrays):
            self.bufs[k] = yield from upload_steps(dev, arrays[k])
        yield
        self.timings["upload_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self._accel(scene, st_boxes, stores, mats, lv_boxes)
        yield
        # FR8: strand pieces, one BLAS under their own TLAS (masked off when the scene has none)
        hb, hbuf = _aabb_blas(dev, st_lo, st_hi)
        self.hair_tlas, hil = _tlas(dev, [hb], [np.eye(4)[:3]], mask=0xFF if self.n_pieces else 0)
        self.keep += [hbuf, hb, hil]
        self._fx_accel(arrays)
        # FR9: posed tets, one BLAS a shell, under their own TLAS (instance k = shell k)
        self.shell_blas: list = []
        for k in range(len(self.shells)):
            self.shell_blas.append(_aabb_blas(dev, *self._tet_boxes(k)))
        if not self.shells:
            self.shell_blas.append(_aabb_blas(dev, np.zeros((1, 3)), np.ones((1, 3))))
        self._shell_tlas()
        self.timings["bvh_s"] = time.perf_counter() - t0
        yield
        self.flags = {**self._field_flags, "g_mm_unit": 1.0e-3 / float(getattr(scene, "unit_scale", 1.0)), "g_px_angle": 0.0,
                      "g_n_hero": 0, "g_n_inst": len(scene.fields), "g_mo_inst": -1, "g_so_inst": -1, "g_has_vn": 0, "g_cp_first": 0, "g_cp_mo": 0, "g_use_passes": 0, "g_use_guides": 0,
                      "g_thin": int(any(_thin(scene.materials[me.material]) for me in scene.meshes))}  # glass panes
        self.flags["g_cp_first"] = getattr(self, "_first_tri", 0)
        self.flags.update(getattr(self, "_flags", {}))
        self.accum = dev.create_buffer(usage=BUF, element_count=self.width * self.height, struct_size=16)
        self.clear()

        # sun (Scene.with_lamp_geometry: the same parameters the Warp renderer uploads)
        sun = self._geo.sun
        self.sun = sun
        t0 = time.perf_counter()
        prog, self.kernel = self._main_kernel()
        self.timings["compile_s"] = time.perf_counter() - t0
        # the scene block R: written once here, then bound with one call a dispatch
        self.res = dev.create_shader_object(spy.ReflectionCursor(prog)["R"])
        self._fill(spy.ShaderCursor(self.res))
        # FR4: the real-time block RT (light cache + G-buffer); off for still renders (realtime.RealtimeFrame sets
        # it). Film mode's program has none.
        self.rt_obj, self._rt_keep = None, None
        if self._has_rt:
            from .realtime import rt_off

            self.rt_obj, self._rt_keep = rt_off(dev, prog)
        self.prog = prog
        self.samples = 0
        self._chunk_cap: int | None = None  # most samples a dispatch, from the first render's timing
        self.seconds = 0.0

    def plan_retile(self, scene) -> dict | None:
        """What ``retile`` has to upload for ``scene``, decoded; None when it can't take it. Reads only: on any thread."""
        from orrunrender import field_layout as G

        at = self._retiles
        undrawn = frozenset(G.FCHANNELS if self._fr6 is None else ())  # this core holds none of them (no skin)
        if self.ntc_models or not _same_but_tiles(self.scene_in, scene):
            return None
        ups, seen, where, stores = [], {}, {}, {}
        for a, f, b in zip(self._field_in, self._fine_in, scene.fields, strict=True):
            if id(a.bricks) in seen:
                if seen[id(a.bricks)] is not b.bricks:
                    return None  # instances of one store that now have a store each
                continue
            seen[id(a.bricks)] = b.bricks
            si = stores[id(b.bricks)] = self.stores[id(a.bricks)]
            own, new = self._tile_at[si], b.bricks
            if new is a.bricks:
                continue
            if si in self._room_at and _is_quick(f.bricks, new):
                room = self._room_at[si]
                now = [n for n in own if n in new.channels and n in room]  # (one the fine tiles lack waits for them)
                changed = {n: np.arange(new.levels[0].ntiles) for n in now}
                where[si] = {**{n: own[n] for n in own if n in G.CHANNELS}, **{n: (QUICK_R, room[n]) for n in now}}
            else:
                changed = _changed_tiles(f.bricks, new, undrawn)
                if changed is None or any(n not in own for n in changed):
                    return None
                where[si] = own
            for name, ti in changed.items():
                r, t0 = where[si][name]
                buf, data = _tile_bytes(new, name, ti)
                size = data.shape[1]
                cut = np.nonzero(np.diff(ti) != 1)[0] + 1  # runs of neighbouring tiles go up together
                ups += [(buf, t0 * (size // (r * r)) + int(run[0]) * size, np.ascontiguousarray(rows).reshape(-1))
                        for run, rows in zip(np.split(ti, cut), np.split(data, cut), strict=True)]
        if len(stores) != len(seen):
            return None
        return {"at": at, "scene": scene, "ups": ups, "where": where, "stores": stores}

    def retile(self, scene, enc, plan: dict | None = None) -> bool:
        """Draw ``scene`` from now on, when it differs from the one drawn only in its fields' surface tiles (a brush
        stroke, or with ``room`` all of them at ``QUICK_R``): the changed tiles are decoded and uploaded in ``enc``,
        nothing else is made again. ``plan``: ``plan_retile``'s, made ahead. False, with nothing changed, when it
        differs in more (make a new renderer)."""
        if plan is None or plan["at"] != self._retiles or plan["scene"] is not scene:
            plan = self.plan_retile(scene)
        if plan is None:
            return False
        for buf, start, data in plan["ups"]:
            enc.upload_buffer_data(self.bufs[buf], start, data)
        self._point(plan["where"], plan["stores"], scene, enc)
        self._retiles += 1
        self.stores = {**{k: v for k, v in self.stores.items() if v not in plan["stores"].values()}, **plan["stores"]}
        fine = {si for si, w in plan["where"].items() if w is self._tile_at[si]}
        self._fine_in = [b if plan["stores"][id(b.bricks)] in fine else f
                         for f, b in zip(self._fine_in, scene.fields, strict=True)]
        self.scene_in, self._field_in = scene, list(scene.fields)
        self.scene = _with_fields(self.scene, scene.fields)
        self._geo.scene = _with_fields(self._geo.scene, scene.fields)
        return True

    def _point(self, where: dict, stores: dict, scene, enc) -> None:
        """The instances of each store read their tiles at ``where[store][channel]`` = (side, first texel)."""
        from orrunrender import field_layout as G

        if not self._room_at:
            return
        sides, firsts = self._fr6 if self._fr6 is not None else (None, None)
        for k, f in enumerate(scene.fields):
            w = where.get(stores[id(f.bricks)])
            if w is None:
                continue
            for c, name in enumerate(G.CHANNELS):
                self.np_inst[k]["r"][c], self.np_inst[k]["t0"][c] = w.get(name, (0, 0))
            for c, name in enumerate(G.FCHANNELS if sides is not None else ()):
                sides[k, c], firsts[k, c] = w.get(name, (0, 0))
        for name, v in (("g_inst", self.np_inst), ("g_f_r", sides), ("g_f_t0", firsts)):
            if v is not None:
                enc.upload_buffer_data(self.bufs[name], 0, np.ascontiguousarray(v).reshape(-1).view(np.uint8))

    def close(self) -> None:
        """Free the GPU device this renderer made (one passed in stays open). SlangPy keeps every device alive
        until it is closed, so a renderer that only dropped its reference held ~0.5 GB (lavapipe: host RAM) for
        the rest of the process."""
        dev = self.__dict__.pop("dev", None)
        if dev is not None and self.__dict__.pop("_own_dev", False):
            self.__dict__.clear()
            dev.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001  (interpreter shutdown)
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _strand_shutter(self, scene) -> float:
        """Motion blur of strands: film mode only (FilmRenderer)."""
        return 0.0

    def _check(self, scene) -> None:
        """Refuse what this core can't render (FilmRenderer takes full scenes)."""
        if scene.gaussians is not None and len(scene.gaussians):
            raise ValueError("the Slang core renders no splats (splats are import/export only)")
        for f in scene.fields:
            if scene.materials[f.material].is_emissive:
                raise ValueError(f"field {f.name}: field surfaces can't be lights yet; use a mesh or a lamp")

        if scene.volumes or any(int(getattr(f, "priority", 0)) > 0 for f in scene.fields):
            raise ValueError("the Slang FR1 core has no volumes or hero instances (FilmRenderer has)")

    def _extra(self, scene, arrays: dict, stores: dict) -> None:
        """Hook: more scene arrays (FilmRenderer). The base binds the film block's defaults plus the triangles,
        lights and lamps (film.light_arrays: mesh hits, light-tree NEE and lamp crossings in pt.slang)."""
        from .film import empty_arrays, light_arrays

        a = empty_arrays()
        light_arrays(self, scene, self._geo, a)
        self._copies(scene, a)
        if scene.night is not None:
            a.update(night.arrays(scene.night))
        if self.has_sss and scene.fields:  # skin tiles (FR6 float channels) for per-surface skin
            from .film import FilmRenderer

            FilmRenderer._fields_fr6(self, scene, a, stores, float(getattr(scene, "unit_scale", 1.0)))  # noqa: SLF001
        arrays.update(a)

    _per_copy: list = []  # per mesh (first, slots, mask) of the attributes its copies have of their own (FilmRenderer)

    def _copies(self, scene, a: dict) -> None:
        """Which triangle BLASes there are and where each stands: runs of meshes drawn once, a mesh with copies by itself, then
        a row for every TLAS instance of them in the order ``_accel`` adds them (g_cp_i, g_cp_m)."""
        self._tri_runs: list[tuple] = []  # (first triangle, end, copies' matrices or None)
        at = 0
        ids, mats, row = [], [], 0
        for k, m in enumerate(scene.meshes):
            n = len(m.triangles)
            if at >= self.lamp_base:
                break
            if m.copies is not None:
                if n and len(m.copies):
                    self._tri_runs.append((at, at + n, np.asarray(m.copies, np.float32)))
                    c = np.zeros((len(m.copies), 4), np.int32)
                    c[:, 0], c[:, 1] = at, row + np.arange(len(c))
                    if self._per_copy and self._per_copy[k][2]:
                        first, slots, mask = self._per_copy[k]
                        c[:, 2], c[:, 3] = first + slots * np.arange(len(c)), mask
                    ids.append(c)
                    mats.append(np.asarray(m.copies, np.float32).reshape(-1, 4))
                    row += len(c)
            elif n:
                if self._tri_runs and self._tri_runs[-1][2] is None and self._tri_runs[-1][1] == at:
                    self._tri_runs[-1] = (self._tri_runs[-1][0], at + n, None)
                else:
                    self._tri_runs.append((at, at + n, None))
                    ids.append(np.array([[at, -1, 0, 0]], np.int32))
            at += n
        if ids:
            a["g_cp_i"] = np.concatenate(ids)
        if mats:
            a["g_cp_m"] = np.concatenate(mats)

    def _accel(self, scene, st_boxes, stores, mats, lv_boxes) -> None:
        """BLAS per store (procedural brick boxes) and per uploaded coarse level, TLAS over the field instances.
        FR5: a field instance is one TLAS entry per uploaded level (id = instance | level << 20, mask MASK_PLAIN
        for level 0, 1 << (1 + level) for coarse ones: ordinary rays see level 0 only). Shell-carried instances
        (FR9) are one MASK_SHELL entry: no coarse copies."""
        dev = self.dev
        blases = []
        for lo, hi in st_boxes:
            b, buf = _aabb_blas(dev, lo, hi)
            blases.append(b)
            self.keep.append(buf)
        lv_blas = {}
        for (si, lvl), (lo, hi) in lv_boxes.items():
            b, buf = _aabb_blas(dev, lo, hi)
            lv_blas[(si, lvl)] = b
            self.keep += [b, buf]
        entries = []
        for k, inst in enumerate(scene.fields):
            si = stores[id(inst.bricks)]
            if getattr(inst, "shell", None) is not None:
                entries.append((k, 0, blases[si], MASK_SHELL))
                continue
            entries.append((k, 0, blases[si], MASK_PLAIN))
            for lvl in range(1, 9):
                if (si, lvl) in lv_blas:
                    entries.append((k, lvl, lv_blas[(si, lvl)], 1 << min(1 + lvl, 7)))
        # mesh triangles (opaque: field_plain commits them) and lamp triangles (non-opaque: noted, never committed)
        from .film import _tri_blas

        verts, tris = self._tri
        moved = len(entries)  # what move_instance may move
        self._first_tri = moved
        places = [mats[k] for k, *_ in entries]
        for lo_t, hi_t, copies in (*self._tri_runs, (self.lamp_base, len(tris), None)):
            if hi_t > lo_t:
                b, bufs = _tri_blas(dev, verts, tris[lo_t:hi_t], opaque=lo_t < self.lamp_base)
                at = [np.eye(4)[:3]] if copies is None else list(copies)
                entries += [(TRI_ID, 0, b, MASK_PLAIN)] * len(at)
                places += at
                self.keep += [b] + bufs
        if entries:
            self.tlas, il = _tlas_entries(dev, entries, places)
        else:  # strands only: a masked-off dummy instance keeps the binding valid
            db, dbuf = _aabb_blas(dev, np.zeros((1, 3)), np.ones((1, 3)))
            self.tlas, il = _tlas(dev, [db], [np.eye(4)[:3]], mask=0)
            self.keep += [db, dbuf]
        self.il, self.il_entries = il, entries[:moved]
        self.blases = blases
        self.keep += blases + [il]

    def _main_kernel(self) -> tuple:
        """(program, compute kernel) this renderer draws with. ``still``: the full one when a view on this device has
        made it already (nothing left to compile), else one without the code the scene has no use for."""
        if not self._still or ("pt.slang", ("pt_main",), int(self.ntc_mode)) in device_kernels(self.dev):
            return self.shared_kernel("pt.slang", ["pt_main"])
        return shared_kernel(self.dev, "pt.slang", ["pt_main"], self.ntc_mode, self.still_switches())

    def still_switches(self) -> dict[str, bool]:
        """pt.slang's link-time switches for this scene (``still``): False for what it has none of."""
        return {"PT_LIVE": False, "PT_STRANDS": self.n_pieces > 0,
                "PT_PRINCIPLED": any(m.bsdf is not None for m in self.scene.materials),
                "PT_SSS": bool(self.has_sss), "PT_NIGHT": self.scene.night is not None, "PT_THIN": bool(self.flags["g_thin"])}

    # -- programs: every program that reads tiles links the neural tier's mode (field.slang NTC_MODE) ---------------
    def ntc_constants(self):
        """The module exporting this renderer's NTC_MODE, or None when no store is neural."""
        return ntc_constants(self.dev, self.ntc_mode)

    def link(self, modules: list, entries: list):
        """link_program over ``modules`` (entry points named in the first) with the neural tier's mode."""
        return link_program(self.dev, modules, entries, self.ntc_mode)

    def load_program(self, file: str, entries: list):
        return load_program(self.dev, file, entries, self.ntc_mode)

    def shared_kernel(self, file: str, entries: list):
        return shared_kernel(self.dev, file, entries, self.ntc_mode)

    def _ntc_pick(self, scene, textures: str, budget, settings, log) -> tuple[dict, list]:
        """{id(store): NtcModel} for the stores that go neural, and the stores auto wanted neural but found no cached
        model for."""
        from orrunrender import field_layout as G

        if textures == "full":
            return {}, []
        if not self._ntc_allowed():
            return {}, []
        stores, seen, total = [], set(), 0  # candidates (eligible stores) and every store's texel bytes
        for inst in scene.fields:
            bs = inst.bricks
            if id(bs) in seen:
                continue
            seen.add(id(bs))
            lv = bs.levels[0]
            rs = [bs.channels[n].r for n in G.CHANNELS if n in bs.channels and lv.facing is not None and n in lv.tiles]
            nbytes = lv.ntiles * max(rs) ** 2 * NTC.TEXEL_BYTES if rs else 0
            total += nbytes
            if not NTC.eligible(bs):
                stores.append((bs, nbytes))
        if textures == "neural":
            return {id(bs): NTC.model_for(bs, self.dev, settings, log=log) for bs, _ in stores}, []
        if budget is None:
            budget = int(float(os.environ.get("ORRUN_TEXTURE_BUDGET_MB", "") or 2048) * (1 << 20))
        models, wanted = {}, []
        for bs, b in sorted(stores, key=lambda x: -x[1]):
            if total <= budget:
                break
            m = NTC.cached(bs, settings)
            if m is None:
                wanted.append(bs)
                continue
            models[id(bs)] = m
            total -= b - m.nbytes()
        if models or wanted:
            log(f"textures auto: {len(models)} store(s) neural, {len(wanted)} want a bake; tiles {total / 2**20:.0f} MB")
        return models, wanted

    def _ntc_allowed(self) -> bool:
        """The neural tier is on for every mode of this renderer."""
        return True

    # -- FR9 shells (as the retired Warp renderer posed them) ---------------------
    def _shell_arrays(self, scene) -> dict:
        """Shells carrying instances (``FieldInstance.shell``, a ``shell.ShellMap``; instances sharing one ShellMap
        are its group, placed in its rest world by their matrices), checked to hold their stores' surfaces."""
        from orrunrender import field_tiles as FT

        self.shells: list = []
        groups: dict[int, list[int]] = {}
        for i, inst in enumerate(scene.fields):
            sh = getattr(inst, "shell", None)
            if sh is None:
                continue
            if id(sh) not in groups:
                groups[id(sh)] = []
                self.shells.append(sh)
            groups[id(sh)].append(i)
        for sh in self.shells:  # the rest shell must hold every carried surface (no relief on Slang yet: FR6)
            for i in groups[id(sh)] if not sh.trims else ():
                inst = scene.fields[i]
                cov = sh.coverage(inst.bricks, inst.matrix, relief=0.0, margin=0.05 * inst.bricks.cell_at(0),
                                  samples=200000)
                if not cov["ok"]:
                    raise ValueError(f"shell {sh.name} doesn't hold field {inst.name}: {cov['outside']} of "
                                     f"{cov['samples']} surface samples outside it, {cov['overlap']} where it overlaps itself")
        on = np.zeros(max(len(self.shells), 1), np.int32)
        for k, sh in enumerate(self.shells):
            if sh.sheet:
                if len(groups[id(sh)]) != 1:
                    raise ValueError(f"shell {sh.name}: drawn on its sheet, it carries one field, not {len(groups[id(sh)])}")
                on[k] = groups[id(sh)][0] + 1
        ish = np.full(max(len(scene.fields), 1), -1, np.int32)
        tv, t0 = [], []
        self._sh_v0, self._sh_t0 = [], []
        self._sh_now = []
        nv = nt = 0
        shared: dict[int, tuple[int, np.ndarray]] = {}  # the pieces of one shell (``ShellMap.carve``) share its vertices
        for k, sh in enumerate(self.shells):
            ish[groups[id(sh)]] = k
            key = id(sh.whole if sh.whole is not None else sh)
            if key not in shared:
                shared[key] = nv, sh.posed_shell
                nv += len(shared[key][1])  # every layer of the shell (C3: inner, sheet, outer)
            v0, now = shared[key]
            tv.append(sh.tets + v0)
            t0.append(nt)
            self._sh_v0.append(v0)
            self._sh_t0.append(nt)
            self._sh_now.append(now)
            nt += len(sh.tets)
        self._sh_last = [None] * len(self.shells)
        ntt, nvv = max(nt, 1), max(nv, 1)
        self._tet_m = np.zeros((ntt, 3, 4), np.float32)
        self._sv = {k: np.zeros((nvv, 4), np.float32) for k in ("x", "prev", "next")}
        self._sv_a = np.zeros((nvv, 3, 4), np.float32)
        for k, v0 in enumerate(self._sh_v0):
            self._pose_rows(k, self._sh_now[k], verts=v0 not in self._sh_v0[:k])
        creases = any(FT.WRINKLES[0] in i.bricks.channels for i in scene.fields if getattr(i, "shell", None) is not None)
        rest = np.zeros((nvv if on.any() or creases else 1, 4), np.float32)  # a sheet's hit is placed at rest by its vertices
        if on.any() or creases:
            for sh, v0 in zip(self.shells, self._sh_v0, strict=True):
                rest[v0:v0 + len(sh.rest_shell), :3] = sh.rest_shell
        self._sv_wr = np.zeros((nvv if creases else 1, 4), np.float32)
        for sh, v0 in zip(self.shells, self._sh_v0, strict=True):
            self._wrinkle_rows(sh, v0)
        return {"g_sv_wr": self._sv_wr, "g_inst_shell": ish, "g_sh_tet0": np.asarray(t0 or [0], np.int32), "g_sh_on": on,
                "g_tet_v": np.concatenate(tv).astype(np.int32) if tv else np.zeros((1, 4), np.int32),
                "g_tet_m": self._tet_m, "g_sv_x": self._sv["x"], "g_sv_a": self._sv_a,
                "g_sv_prev": self._sv["prev"], "g_sv_next": self._sv["next"],
                "g_sv_mo": np.zeros((1, 4), np.float32), "g_sv_rest": rest}

    def _wrinkle_rows(self, sh, v0: int) -> None:
        if len(self._sv_wr) > 1:  # (a sheet's hit reads the middle layer, a tet between layers any of its corners)
            g = sh.wrinkle
            self._sv_wr[v0:v0 + len(sh.rest_shell), :3] = 0.0 if g is None else np.tile(g, (len(sh.rest_shell) // len(g), 1))

    def _pose_rows(self, k: int, ps: np.ndarray, prev=None, next=None, verts: bool = True) -> None:
        sh = self.shells[k]
        A, b, det = sh.maps(ps)
        if (det <= 0).any() and not sh.sheet:
            raise ValueError(f"shell {sh.name}: {int((det <= 0).sum())} posed tets are folded or flat; a thinner "
                             "shell (ShellMap.build inner/outer) or a smoother pose")
        t0, v0, n = self._sh_t0[k], self._sh_v0[k], len(ps)
        self._tet_m[t0:t0 + len(A), :, :3] = A
        self._tet_m[t0:t0 + len(A), :, 3] = b
        if not verts:  # another piece of the same shell wrote them
            return
        VA = sh.vertex_maps(ps)
        self._sv_a[v0:v0 + n, :, :3] = VA
        self._sv["x"][v0:v0 + n, :3] = ps
        self._sv["prev"][v0:v0 + n, :3] = ps if prev is None else np.asarray(prev, np.float64).reshape(n, 3)
        self._sv["next"][v0:v0 + n, :3] = ps if next is None else np.asarray(next, np.float64).reshape(n, 3)

    def _tet_boxes(self, k: int):
        ps = self._sh_now[k]
        Y = ps[self.shells[k].tets]
        pad = 1e-6 * float(np.ptp(ps, axis=0).max() or 1.0)
        return Y.min(1) - pad, Y.max(1) + pad

    def _shell_tlas(self) -> None:
        eye = np.eye(4)[:3]
        blases = [b for b, _buf in self.shell_blas]
        self.shell_tlas, self._shell_il = _tlas(self.dev, blases, [eye] * len(blases),
                                                0xFF if self.shells else 0)

    def pose_shell(self, k: int, verts, normals=None) -> None:
        """FR9: shell ``k`` (in scene order) takes a new pose: the skin sheet's posed vertices (and normals; default
        from the posed triangles), as ``Renderer.pose_shell``. Bricks and tiles stay glued to the rest store; the
        tet maps, vertex maps and the shell's BLAS are rebuilt, and samples so far are dropped."""
        if not 0 <= int(k) < len(self.shells):
            raise IndexError(f"shell {k}: the scene has {len(self.shells)}")
        k = int(k)
        sh = self.shells[k]
        if sh.whole is not None:
            raise ValueError(f"shell {sh.name} is a piece of another: pose that one and carve it again")
        was = sh.posed, sh.posed_normals
        sh.pose(verts, normals)
        ps = sh.posed_shell
        try:
            self._pose_rows(k, ps, prev=self._sh_now[k])
        except ValueError:  # a refused (folded) pose leaves the shell as it was drawn
            sh.posed, sh.posed_normals = was
            raise
        self._sh_last[k], self._sh_now[k] = self._sh_now[k], ps
        self._wrinkle_rows(sh, self._sh_v0[k])
        for name, arr in (("g_tet_m", self._tet_m), ("g_sv_x", self._sv["x"]), ("g_sv_a", self._sv_a),
                          ("g_sv_prev", self._sv["prev"]), ("g_sv_next", self._sv["next"]), ("g_sv_wr", self._sv_wr)):
            self.bufs[name].copy_from_numpy(np.ascontiguousarray(arr).reshape(-1).view(np.uint8))
        self.shell_blas[k] = _aabb_blas(self.dev, *self._tet_boxes(k))
        self._shell_tlas()
        self._fill(spy.ShaderCursor(self.res))
        self.clear()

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
            "prev_pos": spy.float4(0.0, 0.0, 0.0, 1.0), "prev_right": spy.float4(0.0, 0.0, 0.0, 0.0),
            "prev_up": spy.float4(0.0, 0.0, 0.0, 0.0), "prev_fwd": spy.float4(0.0, 0.0, 0.0, 0.0), "has_prev": 0,
        }
        if sun is not None:
            f["sun_dir"] = spy.float4(*map(float, sun["dir"]), float(sun["cos"]))
            f["sun_rgb"] = spy.float4(*map(float, sun["rgb"]), float(sun["pdf"]))
            f["sun_on"] = 1
            f["p_sun"] = 0.5 if getattr(self, "n_lights", 0) > 0 else 1.0  # as film mode's LampInfo.p_sun
        return f

    def _fx_accel(self, arrays: dict) -> None:
        """The things that glow (glow.slang): the round cones' boxes over the shutter, the energy surfaces' triangles."""
        from .film import _tri_blas

        dev = self.dev
        cones, sheets = getattr(self, "has_glow", False), getattr(self, "has_energy", False)
        blases, masks = [], []
        if cones:
            lo = np.full((len(arrays["g_gl_a"]), 3), np.inf, np.float32)
            hi = -lo
            for e in "ab":
                p, v = arrays[f"g_gl_{e}"], 0.5 * np.abs(arrays[f"g_gl_v{e}"][:, :3])
                lo = np.minimum(lo, p[:, :3] - v - p[:, 3:])
                hi = np.maximum(hi, p[:, :3] + v + p[:, 3:])
            pad = 2e-7 * np.maximum(np.abs(lo), np.abs(hi))  # (positions are 32-bit)
            b, buf = _aabb_blas(dev, lo - pad, hi + pad)
            blases.append(b)
            masks.append(0x01)
            self.keep += [b, buf]
        if sheets:
            b, bufs = _tri_blas(dev, arrays["g_en_v"][:, :3], arrays["g_en_tri"][:, :3])
            blases.append(b)
            masks.append(0x02)
            self.keep += [b, *bufs]
        if not blases:  # (nothing: a box no ray sees. Never next to real things: lavapipe loses them beside it)
            b, buf = _aabb_blas(dev, np.full((1, 3), 1e6, np.float32), np.full((1, 3), 1e6 + 1, np.float32))
            blases.append(b)
            masks.append(0)
            self.keep += [b, buf]
        self.fx_tlas, il = _tlas(dev, blases, [np.eye(4)[:3]] * len(blases), masks)
        self.keep.append(il)

    def _ground_textures(self, names: list, res: int) -> None:
        """The scene's ground materials as two texture arrays with mips (one white texel without any)."""
        if not names:
            one = [[np.full((1, 1, 4), 255, np.uint8)]]
            self.gd_tex = ground_textures(self.dev, one, one)
            return
        kept = device_kernels(self.dev)  # a changed shot makes a new renderer: the same materials stay on the card
        key = "ground textures"
        want = (tuple(names), res, str(GD.folder()))
        got = kept.get(key)
        if got is None or got[0] != want:
            got = kept[key] = (want, ground_textures(self.dev, *GD.texture_mips(names, res)))
        self.gd_tex = got[1]

    def _fill(self, cur) -> None:
        cur["g_tlas"] = self.tlas
        cur["g_hair_tlas"] = self.hair_tlas
        cur["g_n_pieces"] = int(self.n_pieces)
        cur["g_fx_tlas"] = self.fx_tlas
        cur["g_shell_tlas"] = self.shell_tlas
        cur["g_n_shells"] = len(self.shells)
        for k, v in self.bufs.items():
            cur[k] = v
        for k, v in self.flags.items():
            cur[k] = v
        cur["g_gd_ca"], cur["g_gd_nr"], cur["g_gd_smp"] = self.gd_tex
        cur["g_accum"] = self.accum
        cur["g_dispatch_w"] = DISPATCH_W

    _has_rt = True  # the program declares the FR4 block RT (pt.slang does, film.slang not)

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
        if self._chunk_cap is None and spp > 1 and not is_cpu_adapter(self.dev.info.adapter_name, 0):
            # one sample alone first, timed: a dispatch must stay well under the OS's GPU watchdog (Windows TDR,
            # 2 s), which otherwise resets the device and leaves a blank picture. Samples are numbered, so
            # chunking never changes the result. (No watchdog on lavapipe, where the first dispatch also compiles.)
            enc = self.dev.create_command_encoder()
            self.encode(enc, 1, seed, 1)
            self.dev.submit_command_buffer(enc.finish())
            self.dev.wait()
            t1 = time.perf_counter() - t0
            self._chunk_cap = max(1, int(DISPATCH_BUDGET_S / max(t1, 1e-6)))
            self.samples += 1
            spp -= 1
        chunk = min(chunk, self._chunk_cap or chunk)
        while spp > 0:
            # each recorded dispatch holds driver memory until its command buffer is done; tens of thousands in one
            # buffer run a process out of memory maps on Linux (65,530) and crash it
            n = min(spp, chunk * DISPATCHES_PER_SUBMIT)
            enc = self.dev.create_command_encoder()
            self.encode(enc, n, seed, chunk)
            self.dev.submit_command_buffer(enc.finish())
            self.samples += n
            spp -= n
            self.dev.wait()
        self.seconds += time.perf_counter() - t0
        return self.image() if _image else None

    def render_for(self, seconds: float, seed: int = 0, chunk: int = 4) -> np.ndarray:
        """Renders until ``seconds`` of wall time have passed (equal-time comparisons)."""
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            self.render(chunk, seed=seed, chunk=chunk, _image=False)
        return self.image()

    @property
    def stats(self) -> RenderStats:
        return RenderStats(self.samples, self.seconds, f"{self.api}:{self.dev.info.adapter_name}")

    def image(self) -> np.ndarray:
        a = self.accum.to_numpy().view(np.float32).reshape(self.height, self.width, 4)[..., :3]
        return (a.astype(np.float64) / max(self.samples, 1)).astype(np.float32)


# -- the one off-screen "render a picture" call ---------------------------------------------------------------
_DEVICES: dict[str, spy.Device] = {}


def shared_device(api: str | None = None) -> tuple[str, spy.Device]:
    """The process's render device, made once. ``api`` None: Vulkan on the adapter backend.pick() chooses
    (hardware, else lavapipe); "d3d12" only when asked (a portability check, not shipped). Headless: no window
    or surface is needed to render."""
    from . import backend

    a = api or "vulkan"
    if a in _DEVICES:
        return a, _DEVICES[a]
    luid = None
    if a == "vulkan":
        b = backend.pick()
        if not b.usable:
            raise RuntimeError(f"no GPU device for the Slang renderer: {b.reason}")
        luid = b.luid
    cache = shader_cache_dir()  # compiled programs kept between runs: a session's first Rendered needn't compile
    if cache is not None:
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            cache = None
    try:
        _DEVICES[a] = make_device(a, luid=luid, cache=cache)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"no GPU device for {a}: {e}") from e
    return a, _DEVICES[a]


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
    from .film import FilmRenderer

    try:  # the FR1 core when it covers the scene (smaller kernel), else film mode
        SlangRenderer._check(None, scene)
        cls = SlangRenderer
        kw = {**kw, "still": True}
    except ValueError:
        cls = FilmRenderer
    for attempt in range(retries + 1):
        a, dev = shared_device(api)
        try:
            return cls(scene, a, device=dev, **kw).render(spp, seed=seed)
        except RuntimeError:
            if attempt == retries:
                raise
            drop_device(a)
    raise AssertionError("unreachable")
