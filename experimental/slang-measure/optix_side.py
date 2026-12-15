"""Warp + OptiX (NVIDIA warp-optix, alpha): the SAME Warp brick code (orrunrender.field_gpu.walk_brick and the
normal functions) as an OptiX intersection program on hardware-traversed AABBs, so the RT cores do the BVH and
instance work. Hair (FR8 round cones) runs two ways: PR 406's round_cone_hit as a custom intersection, and
OptiX's built-in ROUND_LINEAR curves with per-vertex radius (linear swept spheres = the same round cones). Triangles use the built-in triangle intersector.

Rays are traversed with ``optix_traverse`` (hit objects, no closest-hit program): the raygen reads the hit's
attributes and computes the normal, like the Warp tracer does after its loop."""

from __future__ import annotations

import numpy as np
import warp as wp
import warp_optix as wo

from orrunrender import field_gpu as G
from scenes import cone_bounds
from strand_fr8 import round_cone_hit

RG = wo.ProgramKind.RAYGEN
IS = wo.ProgramKind.INTERSECTION


# -- field -----------------------------------------------------------------------------------------------------
@wo.kernel(kind=RG)
def rg_field(tlas: wp.uint64, org: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec4),
             apron: wp.array(dtype=wp.float16), b_lo: wp.array(dtype=wp.vec3), b_nb: wp.array(dtype=int),
             st_cell: wp.array(dtype=float), st_base: wp.array(dtype=int), smooth: int,
             out: wp.array(dtype=wp.vec4), hit: wp.array(dtype=int)):
    i = wp.tid()
    o4 = org[i]
    d4 = dirs[i]
    d = wp.vec3(d4[0], d4[1], d4[2])
    wp.optix_traverse(tlas, wp.vec3(o4[0], o4[1], o4[2]), d, d4[3], o4[3])
    if wp.optix_hit_object_is_hit():
        t = wp.optix_hit_object_get_ray_tmax()
        p = wp.vec3(wp.optix_uint32_as_float(wp.optix_hit_object_get_attribute(0)),
                    wp.optix_uint32_as_float(wp.optix_hit_object_get_attribute(1)),
                    wp.optix_uint32_as_float(wp.optix_hit_object_get_attribute(2)))
        b = int(wp.optix_hit_object_get_attribute(3))
        cell = int(wp.optix_hit_object_get_attribute(4))
        cx = cell & 7
        cy = (cell >> 3) & 7
        cz = (cell >> 6) & 7
        g = G.cell_gradient(apron, b, cx, cy, cz, p - wp.vec3(float(cx), float(cy), float(cz)))
        if smooth == 1:
            gs = G.smooth_gradient(apron, b_nb, b, p)
            lc = wp.length(g)
            ls = wp.length(gs)
            if lc > 0.0 and ls > 0.0:
                c = wp.dot(g, gs) / (lc * ls)
                w = wp.clamp((c - G.EDGE_COS_HI) / (G.EDGE_COS_LO - G.EDGE_COS_HI), 0.0, 1.0)
                w = w * w * (3.0 - 2.0 * w)
                g = g / lc * (1.0 - w) + gs / ls * w
        m = wp.optix_hit_object_get_world_to_object_matrix()
        gw = wp.vec3(m[0, 0] * g[0] + m[1, 0] * g[1] + m[2, 0] * g[2],
                     m[0, 1] * g[0] + m[1, 1] * g[1] + m[2, 1] * g[2],
                     m[0, 2] * g[0] + m[1, 2] * g[1] + m[2, 2] * g[2])
        ln = wp.length(gw)
        n = -wp.normalize(d)
        if ln > 0.0:
            n = gw / ln
        out[i] = wp.vec4(t, n[0], n[1], n[2])
        hit[i] = int(wp.optix_hit_object_get_instance_index())
    else:
        out[i] = wp.vec4(-1.0, 0.0, 0.0, 0.0)
        hit[i] = -1


@wo.kernel(kind=IS)
def is_field(apron: wp.array(dtype=wp.float16), b_lo: wp.array(dtype=wp.vec3), st_cell: wp.array(dtype=float),
             st_base: wp.array(dtype=int)):
    s = int(wp.optix_get_instance_id())
    c = st_cell[s]
    b = st_base[s] + int(wp.optix_get_primitive_index())
    inv_c = 1.0 / c
    oc = (wp.optix_get_object_ray_origin() - b_lo[b]) * inv_c
    dc = wp.optix_get_object_ray_direction() * inv_c
    tn = wp.optix_get_ray_tmin()
    tf = wp.optix_get_ray_tmax()
    for k in range(3):
        if dc[k] != 0.0:
            t0 = (0.0 - oc[k]) / dc[k]
            t1 = (8.0 - oc[k]) / dc[k]
            tn = wp.max(tn, wp.min(t0, t1))
            tf = wp.min(tf, wp.max(t0, t1))
        elif oc[k] < 0.0 or oc[k] > 8.0:
            tf = -1.0
    if tn < tf:
        bh = G.walk_brick(apron, b, oc, dc, tn, tf)
        if bh.t >= 0.0:
            cell = int(bh.cell[0]) | (int(bh.cell[1]) << 3) | (int(bh.cell[2]) << 6)
            wp.optix_report_intersection(bh.t, 0, wp.optix_float_as_uint32(bh.p[0]),
                                         wp.optix_float_as_uint32(bh.p[1]), wp.optix_float_as_uint32(bh.p[2]),
                                         wp.uint32(b), wp.uint32(cell))


# -- hair ------------------------------------------------------------------------------------------------------
@wo.kernel(kind=RG)
def rg_hair(tlas: wp.uint64, org: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec4),
            cap0: wp.array(dtype=wp.vec4), cap1: wp.array(dtype=wp.vec4), out: wp.array(dtype=wp.vec4),
            hit: wp.array(dtype=int)):
    i = wp.tid()
    o4 = org[i]
    d4 = dirs[i]
    o = wp.vec3(o4[0], o4[1], o4[2])
    d = wp.vec3(d4[0], d4[1], d4[2])
    wp.optix_traverse(tlas, o, d, d4[3], o4[3])
    if wp.optix_hit_object_is_hit():
        t = wp.optix_hit_object_get_ray_tmax()
        k = int(wp.optix_hit_object_get_primitive_index())
        c0 = cap0[k]
        c1 = cap1[k]
        # the normal from the piece itself (built-in curves report no normal)
        r = round_cone_hit(o, d, wp.vec3(c0[0], c0[1], c0[2]), wp.vec3(c1[0], c1[1], c1[2]), c0[3], c1[3])
        out[i] = wp.vec4(t, r[1], r[2], r[3])
        hit[i] = k
    else:
        out[i] = wp.vec4(-1.0, 0.0, 0.0, 0.0)
        hit[i] = -1


@wo.kernel(kind=IS)
def is_capsule(cap0: wp.array(dtype=wp.vec4), cap1: wp.array(dtype=wp.vec4)):
    k = int(wp.optix_get_primitive_index())
    c0 = cap0[k]
    c1 = cap1[k]
    r = round_cone_hit(wp.optix_get_object_ray_origin(), wp.optix_get_object_ray_direction(),
                       wp.vec3(c0[0], c0[1], c0[2]), wp.vec3(c1[0], c1[1], c1[2]), c0[3], c1[3])
    if r[0] > wp.optix_get_ray_tmin() and r[0] < wp.optix_get_ray_tmax():
        wp.optix_report_intersection(r[0], 0)


# -- triangles -------------------------------------------------------------------------------------------------
@wo.kernel(kind=RG)
def rg_tri(tlas: wp.uint64, org: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec4),
           vtx: wp.array(dtype=wp.vec3), idx: wp.array(dtype=int), out: wp.array(dtype=wp.vec4),
           hit: wp.array(dtype=int)):
    i = wp.tid()
    o4 = org[i]
    d4 = dirs[i]
    q = wo.accel_query_ray(tlas, wp.vec3(o4[0], o4[1], o4[2]), wp.vec3(d4[0], d4[1], d4[2]), d4[3], o4[3])
    if q.result:
        k = int(q.primitive_index)
        v0 = vtx[idx[3 * k]]
        n = wp.normalize(wp.cross(vtx[idx[3 * k + 1]] - v0, vtx[idx[3 * k + 2]] - v0))
        out[i] = wp.vec4(q.t, n[0], n[1], n[2])
        hit[i] = k
    else:
        out[i] = wp.vec4(-1.0, 0.0, 0.0, 0.0)
        hit[i] = -1


@wp.kernel
def _records(mats: wp.array(dtype=wp.mat44), handles: wp.array(dtype=wp.uint64), ids: wp.array(dtype=int),
             out: wp.array(dtype=wo.Instance)):
    i = wp.tid()
    out[i] = wo.make_instance(mats[i], handles[i], ids[i], 0, 0xFF, 0)


def _ias(dev, gases, mats34, stores):
    m = np.zeros((len(mats34), 4, 4), np.float32)
    m[:, :3, :] = mats34
    m[:, 3, 3] = 1
    mats = wp.array(m, dtype=wp.mat44, device=dev)
    ids = wp.array(np.asarray(stores, np.int32), dtype=int, device=dev)
    handles = wp.array(np.array([gases[s].id for s in stores], np.uint64), dtype=wp.uint64, device=dev)
    rec = wp.empty(len(m), dtype=wo.Instance, device=dev)
    wp.launch(_records, dim=len(m), inputs=[mats, handles, ids, rec], device=dev)
    return wo.Accel([wo.instances(rec, gases)]), rec


class OptixTracer:
    """``hair_mode``: "custom" (capsule_hit intersection program) or "curves" (built-in ROUND_LINEAR)."""

    def __init__(self, scene, device: str = "cuda:0", hair_mode: str = "custom", smooth: bool = True):
        from scenes import field_arrays

        self.name = "warp-optix" + (f"-{hair_mode}" if scene.kind == "hair" else "")
        self.dev = wp.get_device(device)
        self.scene = scene
        self.keep = []
        dev = self.dev
        import time

        t0 = time.perf_counter()
        if scene.kind == "field":
            fa = field_arrays(scene.fields)
            gases = []
            for lo, hi in zip(fa["st_lo"], fa["st_hi"]):
                lw = wp.array(lo, dtype=wp.vec3, device=dev)
                hw = wp.array(hi, dtype=wp.vec3, device=dev)
                gases.append(wo.Accel([wo.aabbs(lw, hw)]))
                self.keep += [lw, hw]
            self.ias, rec = _ias(dev, gases, fa["inst_mat"], fa["inst_store"])
            self.keep += gases + [rec]
            self.args = [wp.array(fa["apron"], dtype=wp.float16, device=dev),
                         wp.array(fa["b_lo"], dtype=wp.vec3, device=dev),
                         wp.array(fa["b_nb"], dtype=int, device=dev),
                         wp.array(fa["st_cell"], dtype=float, device=dev),
                         wp.array(fa["st_base"], dtype=int, device=dev), 1 if smooth else 0]
            self.build_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            layout = wo.SbtLayout(hit_groups={"default": wo.HitGroup(intersection=is_field)})
            self.pipe = wo.Pipeline(rg_field, sbt=layout, attribute_words=5, max_traversable_depth=2, device=dev)
        elif scene.kind == "hair":
            c0, c1 = scene.cap0, scene.cap1
            self.args = [wp.array(c0, dtype=wp.vec4, device=dev), wp.array(c1, dtype=wp.vec4, device=dev)]
            if hair_mode == "custom":
                blo, bhi = cone_bounds(c0, c1)
                lw = wp.array(blo, dtype=wp.vec3, device=dev)
                hw = wp.array(bhi, dtype=wp.vec3, device=dev)
                self.gas = wo.Accel([wo.aabbs(lw, hw)])
                self.keep += [lw, hw]
                self.build_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                layout = wo.SbtLayout(hit_groups={"default": wo.HitGroup(intersection=is_capsule)})
                self.pipe = wo.Pipeline(rg_hair, sbt=layout, attribute_words=2, max_traversable_depth=1, device=dev)
            else:
                pts = np.stack([c0[:, :3], c1[:, :3]], 1).reshape(-1, 3)
                pw = wp.array(pts, dtype=wp.vec3, device=dev)
                ww = wp.array(np.stack([c0[:, 3], c1[:, 3]], 1).ravel().astype(np.float32), dtype=float, device=dev)
                iw = wp.array((np.arange(len(c0)) * 2).astype(np.uint32), dtype=wp.uint32, device=dev)
                rl = wo.PrimitiveType.ROUND_LINEAR
                self.gas = wo.Accel([wo.curves(pw, ww, iw, curve_type=rl)])
                self.keep += [pw, ww, iw]
                self.build_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                layout = wo.SbtLayout(hit_groups={"default": wo.HitGroup(builtin=rl)})
                self.pipe = wo.Pipeline(rg_hair, sbt=layout, attribute_words=2, max_traversable_depth=1, device=dev)
            self.ias = self.gas
        else:
            vw = wp.array(scene.vtx, dtype=wp.vec3, device=dev)
            iw = wp.array(scene.idx.astype(np.uint32).ravel(), dtype=wp.uint32, device=dev)
            self.gas = wo.Accel([wo.triangles(vw, iw)])
            self.keep += [vw, iw]
            self.args = [vw, wp.array(scene.idx.astype(np.int32).ravel(), dtype=int, device=dev)]
            self.ias = self.gas
            self.build_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            self.pipe = wo.Pipeline(rg_tri, max_traversable_depth=1, device=dev)
        self.compile_s = time.perf_counter() - t0

    def upload(self, rays):
        dev = self.dev
        self.n = rays.n
        self.org = wp.array(rays.org, dtype=wp.vec4, device=dev)
        self.dir = wp.array(rays.dir, dtype=wp.vec4, device=dev)
        self.out = wp.zeros(rays.n, dtype=wp.vec4, device=dev)
        self.hit = wp.zeros(rays.n, dtype=int, device=dev)

    def trace(self):
        wo.launch(self.pipe, dim=self.n, inputs=[self.ias.id, self.org, self.dir, *self.args, self.out, self.hit])

    def sync(self):
        wp.synchronize_device(self.dev)

    def result(self):
        return self.out.numpy(), self.hit.numpy()
