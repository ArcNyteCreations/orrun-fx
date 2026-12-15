"""Render passes for compositing in Blender (and Nuke): the multilayer OpenEXR Cycles writes.

``render_layers(scene, spp)`` renders the beauty image together with its passes and returns them under
Blender's pass names; ``write_blender_exr`` saves them as one multilayer OpenEXR (scene-linear Rec.709
or ACEScg, chromaticities tagged) that Blender's compositor opens as a Render Layer: every pass is a
socket of the Image node and the Cryptomatte node picks mattes from it.

Passes (all averaged over the pixel's samples, like Cycles):

- ``Combined`` RGBA (A = 1, or the share of samples that hit something with ``transparent=True``,
  which also leaves the sky out, like Blender's transparent film).
- Light: ``DiffDir``, ``DiffInd``, ``DiffCol``, ``GlossDir``, ``GlossInd``, ``GlossCol``, ``TransDir``,
  ``TransInd``, ``TransCol``, ``VolumeDir``, ``VolumeInd`` (FR6: light whose path scattered first in a
  volume; no colour pass, as Cycles), ``Emit``, ``Env``. Light on the first surface is split by that surface's
  closures as Cycles does (direct light by each closure's share, later bounces by the shares of the
  sampled direction) and divided by the matching colour pass, so
  ``sum(Col * (Dir + Ind)) + VolumeDir + VolumeInd + Emit + Env = Combined``. Colours are Cycles' closure weight x albedo:
  diffuse = Lambert, sheen and subsurface (subsurface light is diffuse, as in Blender 4 and later);
  glossy = coat, metal, specular, glass reflection and hair (Principled Hair is glossy in Cycles);
  transmission = glass refraction.
- Light groups: ``Combined_<group>`` per ``Material.lightgroup`` / ``Scene.environment_lightgroup``.
- Data: ``Depth`` (Z, distance along the view axis; 1e10 for the sky, as Blender), ``Normal`` (world
  space), ``Position`` (world space), ``AO`` (share of a cosine hemisphere free within ``ao_distance``),
  ``Vector`` (Cycles' layout: XY = motion to the previous frame, ZW = from the next frame, raster pixels
  with y up; zero without ``Scene.camera_prev`` / ``camera_next``). FR4: field instances with
  ``FieldInstance.matrix_prev`` / ``matrix_next`` add their own motion (each sample's hit point is carried by its
  instance's transform to the other frame, then projected by that frame's camera).
- ``CryptoObject``, ``CryptoMaterial``, ``CryptoAsset``: Cryptomatte 1.2 (MurmurHash3_32 ids, three
  ranks layers of two ids each, manifests in the header). Mesh objects are named by ``Mesh.name``,
  splats by ``Gaussians.object_names``; an asset is a name's part before the first "/".
- Splats (extra layer ``Splat``): ``Coverage``, the share of samples whose first hit is a Gaussian.

Blender cannot read deep EXR, so there is no deep output.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

from . import spectral as sp
from .hair import hair_albedo, hair_frame
from .principled import PMat, c4, closures_setup
from .field_gpu import FieldShade, field_normals, field_shade, shade_colour, shade_roughmetal, shell_moved
from .render import Renderer, SplatTree, gaussian_normal, hair_preview, onb_cosine, trace
from .volume import vol_col4, vol_k4, vol_shadow
from .scene import Camera, Scene

CRYPTO_RANKS = 6  # three layers (00, 01, 02) of two id/coverage pairs, Blender's default depth
SKY_DEPTH = 1.0e10


@wp.kernel
def aov_kernel(
    mesh: wp.uint64, tri_mat: wp.array(dtype=int), tri_obj: wp.array(dtype=int),
    mat_albedo: wp.array(dtype=wp.vec3),
    gbvh: SplatTree, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
    g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_albedo: wp.array(dtype=wp.vec3),
    g_obj: wp.array(dtype=int), n_mesh_obj: int, n_mats: int,
    cam_pos: wp.vec3, cam_right: wp.vec3, cam_up: wp.vec3, cam_fwd: wp.vec3, tan_half: float,
    width: int, height: int, sample0: int, n_samples: int, seed: int, ao_dist: float,
    hits: wp.array(dtype=float), depth: wp.array(dtype=float), normal: wp.array(dtype=wp.vec3),
    position: wp.array(dtype=wp.vec3), albedo: wp.array(dtype=wp.vec3), ao: wp.array(dtype=float),
    splat: wp.array(dtype=float), obj_ids: wp.array(dtype=int, ndim=2), mat_ids: wp.array(dtype=int, ndim=2),
    mat_pidx: wp.array(dtype=int), mat_sss: wp.array(dtype=float), g_mat: wp.array(dtype=int),
    g_sss: wp.array(dtype=float), pmats: wp.array(dtype=PMat), p_spec: wp.array(dtype=wp.vec3),
    p_coat: wp.array(dtype=wp.vec3), p_sheen: wp.array(dtype=wp.vec3), p_tab: wp.array(dtype=float),
    n_splat_obj: int,
    gloss: wp.array(dtype=wp.vec3), trans: wp.array(dtype=wp.vec3), vol_a: wp.array(dtype=float),
    to_prev: wp.array(dtype=wp.mat44), to_next: wp.array(dtype=wp.mat44),
    pos_prev: wp.array(dtype=wp.vec3), pos_next: wp.array(dtype=wp.vec3),
):
    pix = wp.tid()
    px = pix % width
    py = pix // width
    aspect = float(height) / float(width)
    for s in range(n_samples):
        rng = wp.rand_init(seed + 7919, (sample0 + s) * width * height + pix)
        sx = (float(px) + wp.randf(rng)) / float(width) * 2.0 - 1.0
        sy = 1.0 - (float(py) + wp.randf(rng)) / float(height) * 2.0
        d = wp.normalize(cam_fwd + cam_right * (sx * tan_half) + cam_up * (sy * tan_half * aspect))
        h = trace(mesh, gbvh, cam_pos, d, -1, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, 1.0e30, 0)
        obj_ids[s, pix] = -1
        mat_ids[s, pix] = -1
        if h.kind == 0:
            if gbvh.vol.n > 0:  # FR6: smoke in front of the sky counts in alpha by its opacity (as Cycles)
                tv = vol_shadow(gbvh.vol, cam_pos, d, 1.0e30, vol_col4(gbvh.vol, wp.vec4(0.0), 0),
                                vol_k4(gbvh.vol, wp.vec4(0.0), 0), wp.randi(rng))
                vol_a[pix] = vol_a[pix] + 1.0 - wp.clamp((tv[0] + tv[1] + tv[2]) / 3.0, 0.0, 1.0)
            continue
        x = cam_pos + h.t * d
        n = h.normal
        skip = int(-1)
        fs = FieldShade()
        fs.ok = 0
        alb = wp.vec3(0.0)
        pid = int(-1)
        sssw = float(0.0)
        if h.kind == 1:
            alb = mat_albedo[tri_mat[h.prim]]
            pid = mat_pidx[tri_mat[h.prim]]
            sssw = mat_sss[tri_mat[h.prim]]
            obj_ids[s, pix] = tri_obj[h.prim]
            mat_ids[s, pix] = tri_mat[h.prim]
        elif h.kind == 3:  # FR1: a field instance; its object id comes after the meshes'
            fm = gbvh.fld.inst_mat[h.prim]
            alb = mat_albedo[fm]
            pid = mat_pidx[fm]
            sssw = mat_sss[fm]
            obj_ids[s, pix] = n_mesh_obj + h.prim
            mat_ids[s, pix] = fm
            fs = field_shade(gbvh.fld, h.prim, h.fb, h.fp, h.fn, h.normal, h.fm)  # FR2: the field's tiles
            if fs.ok == 1:
                alb = shade_colour(gbvh.fld, fs, alb)
        elif h.kind == 4:  # FR8: a strand set; its object id comes after the splats', its material after theirs
            alb = hair_preview(gbvh.st, h.prim)
            obj_ids[s, pix] = n_mesh_obj + gbvh.fld.n + n_splat_obj + gbvh.st.cobj[gbvh.st.curve[h.prim]]
            mat_ids[s, pix] = n_mats + 1
        else:
            n = gaussian_normal(x, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], d)
            alb = g_albedo[h.prim]
            gm = g_mat[h.prim]
            if gm >= 0:
                pid = mat_pidx[gm]
                sssw = g_sss[h.prim]
            obj_ids[s, pix] = n_mesh_obj + gbvh.fld.n + g_obj[h.prim]
            mat_ids[s, pix] = n_mats  # splats share one material entry ("splat") for now
            splat[pix] = splat[pix] + 1.0
            skip = h.prim
        back = int(0)
        if wp.dot(n, d) > 0.0:
            n = -n
            if h.kind != 2:
                back = 1
        ng = n
        if h.kind == 3:  # FR3: the surface actually hit (new rays leave on its side); the smooth or tile normal shades
            fnr = field_normals(h.fg, h.normal, fs, d)
            ng = fnr.ng
            n = fnr.n
        pm = PMat()
        if pid >= 0:
            pm = pmats[pid]
        if fs.ok == 1:
            rmv = shade_roughmetal(gbvh.fld, fs, pm.roughness, pm.metallic)
            pm.roughness = rmv[0]
            pm.metallic = rmv[1]
        # colour passes, as Cycles' surface_shader_diffuse / _glossy / _transmission
        if pid >= 0:
            cl = closures_setup(pm, c4(alb), c4(p_spec[pid]), c4(p_coat[pid]), c4(p_sheen[pid]), sssw,
                                n, -d, back, p_tab)
            albedo[pix] = albedo[pix] + wp.vec3(cl.col_d[0], cl.col_d[1], cl.col_d[2])
            gloss[pix] = gloss[pix] + wp.vec3(cl.col_g[0], cl.col_g[1], cl.col_g[2])
            trans[pix] = trans[pix] + wp.vec3(cl.col_t[0], cl.col_t[1], cl.col_t[2])
        elif h.kind == 4:  # hair: a glossy closure in Cycles
            hp = gbvh.st.hair[gbvh.st.curve[h.prim]]
            cov = h.t * tan_half / float(width) / h.fp[0]
            fr = hair_frame(h.fn, n, -d, cov, wp.vec4(hp[0], hp[1], hp[2], hp[0]), hp[3],
                            gbvh.st.hair2[gbvh.st.curve[h.prim]][2])
            hal = hair_albedo(fr)
            gloss[pix] = gloss[pix] + wp.vec3(hal[0], hal[1], hal[2])
        else:
            albedo[pix] = albedo[pix] + alb
        hits[pix] = hits[pix] + 1.0
        depth[pix] = depth[pix] + wp.dot(x - cam_pos, cam_fwd)
        normal[pix] = normal[pix] + n
        position[pix] = position[pix] + x
        xp = x  # FR4: where the point is at the previous / next frame (a field instance with motion carries it)
        xn = x
        if h.kind == 3:
            xp = wp.transform_point(to_prev[h.prim], x)
            xn = wp.transform_point(to_next[h.prim], x)
            if h.ftet >= 0:  # FR9: through a posed shell, the point follows its tet's corners
                xp = shell_moved(gbvh.fld, h.ftet, x, 1)
                xn = shell_moved(gbvh.fld, h.ftet, x, 0)
        pos_prev[pix] = pos_prev[pix] + xp
        pos_next[pix] = pos_next[pix] + xn
        o = x + ng * h.eps
        if h.kind == 2:
            o = x
        if h.kind == 4:  # FR8: from exactly on the fibre, skipping its piece
            o = x
            skip = -2 - h.prim
        ad = onb_cosine(ng, wp.randf(rng), wp.randf(rng))
        ha = trace(mesh, gbvh, o, ad, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, ao_dist, 0)
        if ha.kind == 0:
            ao[pix] = ao[pix] + 1.0


# ----------------------------------------------------------------------------------- Cryptomatte

def murmur3_32(data: bytes, seed: int = 0) -> int:
    """MurmurHash3, x86 32-bit (the hash Cryptomatte names)."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed & 0xFFFFFFFF
    n = len(data) // 4
    for i in range(n):
        k = struct.unpack_from("<I", data, 4 * i)[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = data[4 * n:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def crypto_hash(name: str) -> int:
    """A name's Cryptomatte id: MurmurHash3_32 with the float exponent kept away from 0 and 255 (the
    spec's rule, so the id read as a float32 is never denormal, inf or NaN)."""
    h = murmur3_32(name.encode("utf-8"))
    exp = (h >> 23) & 0xFF
    if exp in (0, 255):
        h ^= 1 << 23
    return h


def crypto_key(layer: str) -> str:
    """Header key of a Cryptomatte layer: the first 7 hex digits of its name's hash (as Blender)."""
    return f"{murmur3_32(layer.encode('utf-8')):08x}"[:7]


class _CryptoAccum:
    """Per-pixel coverage of each id, accumulated over sample chunks as sparse (pixel, id) counts."""

    def __init__(self, npix: int):
        self.npix = npix
        self.keys = np.zeros(0, dtype=np.int64)
        self.counts = np.zeros(0, dtype=np.int64)

    def add(self, ids: np.ndarray) -> None:  # ids: (samples, npix) int, -1 = nothing
        pix = np.broadcast_to(np.arange(self.npix, dtype=np.int64), ids.shape)
        ok = ids >= 0
        k = pix[ok] * (1 << 32) + ids[ok].astype(np.int64)
        keys = np.concatenate([self.keys, k])
        counts = np.concatenate([self.counts, np.ones(len(k), dtype=np.int64)])
        self.keys, inv = np.unique(keys, return_inverse=True)
        self.counts = np.bincount(inv, weights=counts).astype(np.int64)

    def ranks(self, samples: int, id_floats: np.ndarray, ranks: int = CRYPTO_RANKS) -> np.ndarray:
        """(npix, ranks, 2) float32: per pixel the ``ranks`` largest ids (as float32 bit patterns) and
        their coverage, largest first."""
        out = np.zeros((self.npix, ranks, 2), dtype=np.float32)
        if not len(self.keys):
            return out
        pix = self.keys >> 32
        ids = self.keys & 0xFFFFFFFF
        order = np.lexsort((-self.counts, pix))
        pix, ids, cnt = pix[order], ids[order], self.counts[order]
        first = np.searchsorted(pix, pix, side="left")
        rank = np.arange(len(pix)) - first
        keep = rank < ranks
        out[pix[keep], rank[keep], 0] = id_floats[ids[keep]]
        out[pix[keep], rank[keep], 1] = cnt[keep] / max(samples, 1)
        return out


# ----------------------------------------------------------------------------------- layers

@dataclass
class Layers:
    """Passes by Blender name: each an (h, w, c) float32 array with its channel letters."""
    width: int
    height: int
    space: str
    passes: dict[str, tuple[np.ndarray, str]] = field(default_factory=dict)
    crypto: dict[str, tuple[np.ndarray, dict[str, str]]] = field(default_factory=dict)  # layer -> ranks, manifest

    def __getitem__(self, name: str) -> np.ndarray:
        return self.passes[name][0]


def _raster(cam: Camera, p: np.ndarray, width: int, height: int) -> np.ndarray:
    """World points (..., 3) to raster pixels (x right, y up from the bottom edge), as Cycles."""
    pos, right, up, fwd = cam.basis()
    tan_half = math.tan(math.radians(cam.fov_deg) / 2)
    aspect = height / width
    q = p - pos
    z = np.maximum(q @ fwd, 1e-9)
    sx = (q @ right) / (z * tan_half)
    sy = (q @ up) / (z * tan_half * aspect)
    return np.stack([(sx + 1) * 0.5 * width, (sy + 1) * 0.5 * height], axis=-1)


def field_motion(scene: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Per field instance, world now -> world at the previous and at the next frame (4x4 each; identity where the
    instance has no ``matrix_prev`` / ``matrix_next``). At least one row, as the kernel needs an array."""
    def m4(a):
        m = np.eye(4)
        m[:3, :] = np.asarray(a, np.float64)[:3]
        return m

    prev, nxt = [], []
    for f in scene.fields:
        inv = np.linalg.inv(m4(f.matrix))
        prev.append(np.eye(4) if f.matrix_prev is None else m4(f.matrix_prev) @ inv)
        nxt.append(np.eye(4) if f.matrix_next is None else m4(f.matrix_next) @ inv)
    if not prev:
        prev, nxt = [np.eye(4)], [np.eye(4)]
    return np.array(prev), np.array(nxt)


def _object_names(scene: Scene) -> list[str]:
    names = [m.name for m in scene.meshes] + [f.name for f in scene.fields]
    if scene.gaussians is not None and len(scene.gaussians):
        names += list(scene.gaussians.object_names)
    return names + [st.name for st in scene.strands]


def render_layers(scene: Scene, spp: int, seed: int = 0, device: str | None = None, spectral: bool = False,
                  space: str = "srgb", ao_distance: float = 1.0, transparent: bool = False,
                  chunk: int = 16) -> Layers:
    """Beauty plus every pass above. ``space``: ``srgb`` (scene-linear Rec.709) or ``acescg``."""
    r = Renderer(scene, device=device, spectral=spectral, passes=True)
    combined = r.render(spp, seed=seed).astype(np.float64)
    if space != "srgb":
        combined = r.image(space).astype(np.float64)
    light = {k: v.astype(np.float64) for k, v in r.light_passes(space).items()}
    groups = r.light_group_images(space)
    w, h = r.width, r.height
    npix = w * h
    dev = r.device

    # first-hit data passes
    tri_obj = np.concatenate([np.full(len(m.triangles), i, dtype=np.int32) for i, m in enumerate(scene.meshes)]) \
        if scene.meshes else np.zeros(0, dtype=np.int32)
    if len(tri_obj) < r.tri_mat.shape[0]:  # the renderer pads an empty scene with one hidden triangle
        tri_obj = np.concatenate([tri_obj, np.zeros(r.tri_mat.shape[0] - len(tri_obj), dtype=np.int32)])
    g = scene.gaussians
    g_obj = g.object_index.astype(np.int32) if g is not None and len(g) else np.zeros(1, dtype=np.int32)
    acc = {k: wp.zeros(npix, dtype=float, device=dev) for k in ("hits", "depth", "ao", "splat", "vol_a")}
    acc.update({k: wp.zeros(npix, dtype=wp.vec3, device=dev)
                for k in ("normal", "position", "albedo", "gloss", "trans", "pos_prev", "pos_next")})
    to_prev, to_next = field_motion(scene)
    to_prev_wp = wp.array(to_prev.astype(np.float32), dtype=wp.mat44, device=dev)
    to_next_wp = wp.array(to_next.astype(np.float32), dtype=wp.mat44, device=dev)
    obj_ids = wp.zeros((chunk, npix), dtype=int, device=dev)
    mat_ids = wp.zeros((chunk, npix), dtype=int, device=dev)
    crypto_obj, crypto_mat = _CryptoAccum(npix), _CryptoAccum(npix)
    pos, right, up, fwd = scene.camera.basis()
    tan_half = math.tan(math.radians(scene.camera.fov_deg) / 2)
    tri_obj_wp = wp.array(tri_obj, dtype=int, device=dev)
    g_obj_wp = wp.array(g_obj, dtype=int, device=dev)
    n_splat_obj = len(g.object_names) if g is not None and len(g) else 0
    done = 0
    while done < spp:
        n = min(chunk, spp - done)
        wp.launch(aov_kernel, dim=npix, device=dev, inputs=[
            r.mesh.id, r.tri_mat, tri_obj_wp, r.mat_albedo,
            r.gtree, r.g_pos, r.g_rt, r.g_inv_s, r.g_op, r.g_surfel, r.g_albedo,
            g_obj_wp, len(scene.meshes), len(scene.materials),
            wp.vec3(*pos), wp.vec3(*right), wp.vec3(*up), wp.vec3(*fwd), tan_half,
            w, h, done, n, int(seed), float(ao_distance),
            acc["hits"], acc["depth"], acc["normal"], acc["position"], acc["albedo"], acc["ao"], acc["splat"],
            obj_ids, mat_ids, r.mat_pidx, r.mat_sss, r.g_mat, r.g_sss, r.pmats, r.p_spec, r.p_coat, r.p_sheen,
            r.p_tab, n_splat_obj, acc["gloss"], acc["trans"], acc["vol_a"], to_prev_wp, to_next_wp,
            acc["pos_prev"], acc["pos_next"]])
        crypto_obj.add(obj_ids.numpy()[:n])
        crypto_mat.add(mat_ids.numpy()[:n])
        done += n

    def get(k, c=1):
        a = acc[k].numpy().astype(np.float64)
        return a.reshape(h, w, c) if c > 1 else a.reshape(h, w, 1)

    return _assemble(scene, spp, space, transparent, combined, light, groups, w, h, get, crypto_obj, crypto_mat)


def _assemble(scene: Scene, spp: int, space: str, transparent: bool, combined, light: dict, groups: dict, w: int,
              h: int, get, crypto_obj: "_CryptoAccum", crypto_mat: "_CryptoAccum") -> Layers:
    """Layers from a render's beauty, light passes and light groups plus its first-hit accumulators (``get(name,
    channels)`` -> (h, w, channels) float64 sums) and Cryptomatte counts. Shared by the Warp and Slang renderers."""
    npix = w * h
    hits = get("hits")
    cov = hits / spp
    inv = np.where(hits > 0, 1.0 / np.maximum(hits, 1), 0.0)
    depth = np.where(hits > 0, get("depth") * inv, SKY_DEPTH)
    normal = get("normal", 3) * inv
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    position = get("position", 3) * inv
    cols = {}
    for key, k in (("diff", "albedo"), ("gloss", "gloss"), ("trans", "trans")):
        cc = get(k, 3) / spp  # Cycles: colour passes are means over all samples (sky = 0)
        if space != "srgb":
            cc = sp.xyz_to((cc @ sp.SRGB_TO_XYZ.T), space).astype(np.float64)
        cols[key] = cc
    ao_pass = np.where(hits > 0, get("ao") * inv, 1.0)

    # Cycles divides light passes by their colour pass; where a pixel has light but no colour (a sample
    # mismatch at a splat edge), the colour is taken as 1 so the passes still add up exactly
    split = {}
    for key in ("diff", "gloss", "trans"):
        ldir, lind = light[f"{key}_direct"], light[f"{key}_indirect"]
        col = np.where((cols[key] <= 1e-8) & (np.abs(ldir + lind) > 0), 1.0, cols[key])
        split[key] = (np.divide(ldir, col, out=np.zeros_like(col), where=col > 1e-8),
                      np.divide(lind, col, out=np.zeros_like(col), where=col > 1e-8), col)

    if transparent:
        combined = combined - light["env"]
        alpha = np.minimum(cov + get("vol_a") / spp, 1.0)  # surfaces are opaque; smoke over the sky by its opacity
    else:
        alpha = np.ones_like(cov)
    vector = np.zeros((h, w, 4))
    moving = [f for f in scene.fields if f.matrix_prev is not None or f.matrix_next is not None
              or getattr(f.shell, "prev", None) is not None or getattr(f.shell, "next", None) is not None]
    if scene.camera_prev is not None or scene.camera_next is not None or moving:
        # FR4: camera motion and the motion of field instances (FieldInstance.matrix_prev / matrix_next)
        centre = _raster(scene.camera, position, w, h)
        if scene.camera_prev is not None or any(f.matrix_prev is not None or getattr(f.shell, "prev", None) is not None
                                                for f in moving):
            vector[..., 0:2] = _raster(scene.camera_prev or scene.camera, get("pos_prev", 3) * inv, w, h) - centre
        if scene.camera_next is not None or any(f.matrix_next is not None or getattr(f.shell, "next", None) is not None
                                                for f in moving):
            vector[..., 2:4] = centre - _raster(scene.camera_next or scene.camera, get("pos_next", 3) * inv, w, h)
        vector *= (hits > 0)

    f = np.float32
    out = Layers(w, h, space)
    out.passes = {
        "Combined": (np.concatenate([combined, alpha], axis=-1).astype(f), "RGBA"),
        "Depth": (depth.astype(f), "Z"),
        "Normal": (normal.astype(f), "XYZ"),
        "Position": (position.astype(f), "XYZ"),
        "Vector": (vector.astype(f), "XYZW"),
        "AO": (np.repeat(ao_pass, 3, axis=-1).astype(f), "RGB"),
        "DiffDir": (split["diff"][0].astype(f), "RGB"),
        "DiffInd": (split["diff"][1].astype(f), "RGB"),
        "DiffCol": (split["diff"][2].astype(f), "RGB"),
        "GlossDir": (split["gloss"][0].astype(f), "RGB"),
        "GlossInd": (split["gloss"][1].astype(f), "RGB"),
        "GlossCol": (split["gloss"][2].astype(f), "RGB"),
        "TransDir": (split["trans"][0].astype(f), "RGB"),
        "TransInd": (split["trans"][1].astype(f), "RGB"),
        "TransCol": (split["trans"][2].astype(f), "RGB"),
        "VolumeDir": (light["volume_direct"].astype(f), "RGB"),
        "VolumeInd": (light["volume_indirect"].astype(f), "RGB"),
        "Emit": (light["emit"].astype(f), "RGB"),
        "Env": (light["env"].astype(f), "RGB"),
    }
    for gname, img in groups.items():
        out.passes[f"Combined_{gname}"] = (img.astype(f), "RGB")
    out.passes["SplatCoverage"] = ((get("splat") / spp).astype(f), "X")

    # Cryptomatte
    objects = _object_names(scene)
    materials = [scene.material_name(i) for i in range(len(scene.materials))] + ["splat", "hair"]
    assets = [nm.split("/", 1)[0] for nm in objects]
    asset_names = sorted(set(assets))

    def to_float(hashes: list[int]) -> np.ndarray:
        return np.array(hashes, dtype=np.uint32).view(np.float32) if hashes else np.zeros(1, dtype=np.float32)

    obj_hash = [crypto_hash(nm) for nm in objects]
    mat_hash = [crypto_hash(nm) for nm in materials]
    out.crypto["CryptoObject"] = (crypto_obj.ranks(spp, to_float(obj_hash)).reshape(h, w, -1, 2),
                                  {nm: f"{hh:08x}" for nm, hh in zip(objects, obj_hash)})
    out.crypto["CryptoMaterial"] = (crypto_mat.ranks(spp, to_float(mat_hash)).reshape(h, w, -1, 2),
                                    {nm: f"{hh:08x}" for nm, hh in zip(materials, mat_hash)})
    # assets: object coverage summed by asset
    asset_accum = _CryptoAccum(npix)
    a_index = np.array([asset_names.index(a) for a in assets], dtype=np.int64) if assets else np.zeros(0, np.int64)
    if len(crypto_obj.keys):
        pix = crypto_obj.keys >> 32
        oid = crypto_obj.keys & 0xFFFFFFFF
        keys = pix * (1 << 32) + a_index[oid]
        asset_accum.keys, inv = np.unique(keys, return_inverse=True)
        asset_accum.counts = np.bincount(inv, weights=crypto_obj.counts).astype(np.int64)
    asset_hash = [crypto_hash(nm) for nm in asset_names]
    out.crypto["CryptoAsset"] = (asset_accum.ranks(spp, to_float(asset_hash)).reshape(h, w, -1, 2),
                                 {nm: f"{hh:08x}" for nm, hh in zip(asset_names, asset_hash)})
    return out


def write_blender_exr(path, layers: Layers, view_layer: str = "ViewLayer") -> None:
    """One multilayer OpenEXR (ZIP, float32) with channels ``<view_layer>.<pass>.<channel>``, as Blender
    writes them, plus Cryptomatte layers and manifests."""
    from .exr import write_multilayer  # noqa: PLC0415

    chans: dict[str, np.ndarray] = {}
    for name, (img, letters) in layers.passes.items():
        for i, c in enumerate(letters):
            chans[f"{view_layer}.{name}.{c}"] = img[..., i]
    header: dict[str, str] = {}
    for layer, (ranks, manifest) in layers.crypto.items():
        full = f"{view_layer}.{layer}"
        for j in range(ranks.shape[2] // 2):
            for k, c in enumerate("RGBA"):
                rank, part = 2 * j + k // 2, k % 2
                chans[f"{full}{j:02d}.{c}"] = ranks[:, :, rank, part]
        key = crypto_key(full)
        header[f"cryptomatte/{key}/name"] = full
        header[f"cryptomatte/{key}/hash"] = "MurmurHash3_32"
        header[f"cryptomatte/{key}/conversion"] = "uint32_to_float32"
        header[f"cryptomatte/{key}/manifest"] = json.dumps(manifest, separators=(",", ":"))
    write_multilayer(path, chans, layers.space, header)
