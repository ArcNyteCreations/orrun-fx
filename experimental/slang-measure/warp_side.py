"""The Warp reference tracers: the FR1 field traversal as the renderer runs it (orrunrender.field_gpu), capsule
hair through a wp.Bvh (the renderer's hair primitive, capsule_hit), and triangles through wp.Mesh. All software
traversal on CUDA cores."""

from __future__ import annotations

import numpy as np
import warp as wp

from orrunrender import field_gpu as G
from orrunrender.hair import capsule_hit, capsule_normal


@wp.kernel
def _field_k(fld: G.FieldTree, org: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec4),
             out: wp.array(dtype=wp.vec4), hit: wp.array(dtype=int)):
    i = wp.tid()
    o = org[i]
    d = dirs[i]
    fh = G.field_trace(fld, wp.vec3(o[0], o[1], o[2]), wp.vec3(d[0], d[1], d[2]), o[3], d[3])
    if fh.inst >= 0:
        out[i] = wp.vec4(fh.t, fh.normal[0], fh.normal[1], fh.normal[2])
    else:
        out[i] = wp.vec4(-1.0, 0.0, 0.0, 0.0)
    hit[i] = fh.inst


@wp.kernel
def _cap_k(bvh: wp.uint64, cap0: wp.array(dtype=wp.vec4), cap1: wp.array(dtype=wp.vec4),
           org: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec4), out: wp.array(dtype=wp.vec4),
           hit: wp.array(dtype=int)):
    i = wp.tid()
    o4 = org[i]
    d4 = dirs[i]
    o = wp.vec3(o4[0], o4[1], o4[2])
    d = wp.vec3(d4[0], d4[1], d4[2])
    best = d4[3]
    bk = int(-1)
    q = wp.bvh_query_ray(bvh, o, d)
    k = int(0)
    while wp.bvh_query_next(q, k, best):
        c0 = cap0[k]
        c1 = cap1[k]
        t = capsule_hit(o, d, wp.vec3(c0[0], c0[1], c0[2]), wp.vec3(c1[0], c1[1], c1[2]), c0[3], c1[3])
        if t > o4[3] and t < best:
            best = t
            bk = k
    if bk >= 0:
        c0 = cap0[bk]
        c1 = cap1[bk]
        n = capsule_normal(o + best * d, wp.vec3(c0[0], c0[1], c0[2]), wp.vec3(c1[0], c1[1], c1[2]), c0[3])
        out[i] = wp.vec4(best, n[0], n[1], n[2])
    else:
        out[i] = wp.vec4(-1.0, 0.0, 0.0, 0.0)
    hit[i] = bk


@wp.kernel
def _tri_k(mesh: wp.uint64, org: wp.array(dtype=wp.vec4), dirs: wp.array(dtype=wp.vec4),
           out: wp.array(dtype=wp.vec4), hit: wp.array(dtype=int)):
    i = wp.tid()
    o4 = org[i]
    d4 = dirs[i]
    q = wp.mesh_query_ray(mesh, wp.vec3(o4[0], o4[1], o4[2]), wp.vec3(d4[0], d4[1], d4[2]), d4[3])
    if q.result and q.t > o4[3]:
        n = wp.normalize(q.normal)
        out[i] = wp.vec4(q.t, n[0], n[1], n[2])
        hit[i] = q.face
    else:
        out[i] = wp.vec4(-1.0, 0.0, 0.0, 0.0)
        hit[i] = -1


class WarpTracer:
    name = "warp"

    def __init__(self, scene, device: str = "cuda:0"):
        self.dev = wp.get_device(device)
        self.scene = scene
        self.keep = []
        if scene.kind == "field":
            self.up = G.FieldUpload(scene.fields, self.dev)
        elif scene.kind == "hair":
            c0, c1 = scene.cap0, scene.cap1
            ext = np.abs(c1[:, :3]) * c0[:, 3:4] + c1[:, 3:4]
            lo = wp.array(c0[:, :3] - ext, dtype=wp.vec3, device=self.dev)
            hi = wp.array(c0[:, :3] + ext, dtype=wp.vec3, device=self.dev)
            self.bvh = wp.Bvh(lo, hi)
            self.c0 = wp.array(c0, dtype=wp.vec4, device=self.dev)
            self.c1 = wp.array(c1, dtype=wp.vec4, device=self.dev)
            self.keep += [lo, hi]
        else:
            pts = wp.array(scene.vtx, dtype=wp.vec3, device=self.dev)
            ind = wp.array(scene.idx.astype(np.int32).ravel(), dtype=int, device=self.dev)
            self.mesh = wp.Mesh(points=pts, indices=ind)
            self.keep += [pts, ind]

    def upload(self, rays):
        self.n = rays.n
        self.org = wp.array(rays.org, dtype=wp.vec4, device=self.dev)
        self.dir = wp.array(rays.dir, dtype=wp.vec4, device=self.dev)
        self.out = wp.zeros(rays.n, dtype=wp.vec4, device=self.dev)
        self.hit = wp.zeros(rays.n, dtype=int, device=self.dev)

    def trace(self):
        s = self.scene
        if s.kind == "field":
            wp.launch(_field_k, dim=self.n, inputs=[self.up.tree, self.org, self.dir, self.out, self.hit],
                      device=self.dev)
        elif s.kind == "hair":
            wp.launch(_cap_k, dim=self.n, inputs=[self.bvh.id, self.c0, self.c1, self.org, self.dir, self.out,
                                                    self.hit], device=self.dev)
        else:
            wp.launch(_tri_k, dim=self.n, inputs=[self.mesh.id, self.org, self.dir, self.out, self.hit],
                      device=self.dev)

    def sync(self):
        wp.synchronize_device(self.dev)

    def result(self):
        return self.out.numpy(), self.hit.numpy()
