"""N6: the real-time viewport denoiser, on the GPU, for the 1-spp cached frame (``Renderer(cache=True)``).

The cached frame is not plain path-tracing noise. At the camera's hit, N3c already gives direct light as
(the cache's shadowed / unshadowed ratio) x (unshadowed light samples) plus the cached indirect light, so
what is left is: the jitter of one camera ray per pixel (aliased edges), light-sample noise, rare bright
cache cells, and the cache's cell structure (light that is constant per cell and steps at cell edges).
A temporal filter takes care of the first two; the spatial filter, guided by the G-buffer the cached frame
writes (``Renderer.gbuf``: position, normal, albedo), takes care of the last two.

Per frame, all on the device, one read back:
1. **Demodulate**: divide the frame by the albedo at the first hit, so texture and colour edges survive
   any blur and only light is filtered.
2. **Reproject** (camera motion, static scene): each pixel's world position is projected into the
   previous frame; the four history texels around it are kept where the surface agrees (normal and plane
   distance), the rest is a disocclusion and starts over. History length caps at ``max_history`` frames.
3. **Spatial filter**: an edge-aware a-trous wavelet (5x5 B3 spline, steps 1, 2, 4, ...) over the light,
   with edge stops on normal, plane distance and luminance. The luminance stop widens where the pixel's
   history is short (new pixels get a wide blur, settled pixels a gentle one). The first pass's output
   feeds back into the history, so the history itself is smooth.
4. **Remodulate** with the temporally accumulated albedo (which also anti-aliases edges).

FR4: moving field instances (``Renderer.move_field``) carry their history. The G-buffer says which instance each
pixel's point belongs to, and the renderer gives each instance's motion since the last frame (``field_prev``), so
step 2 projects where the point *was* into the previous camera, and compares the history against the point's previous
position and normal. Meshes and splats are static in the renderer; moving one still needs ``Denoiser.reset``.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

ALB_EPS = 0.02  # albedo floor when dividing it out (dark surfaces keep their noise rather than blow up)
UNLIT_TOL = 0.05  # sky/lamp pixels: history must lie within this share of the distance (sky vs lamp differ ~100%)


@wp.func
def luma(c: wp.vec3) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


@wp.func
def demod(c: wp.vec3, a: wp.vec3) -> wp.vec3:
    return wp.vec3(c[0] / (a[0] + ALB_EPS), c[1] / (a[1] + ALB_EPS), c[2] / (a[2] + ALB_EPS))


@wp.func
def cr_weights(t: float) -> wp.vec4:
    """Catmull-Rom weights of texels -1, 0, 1, 2 for a point t in [0, 1) past texel 0."""
    t2 = t * t
    t3 = t2 * t
    return wp.vec4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)


@wp.kernel
def temporal_kernel(
    accum: wp.array(dtype=wp.vec3), inv_spp: float,
    pos: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3), alb: wp.array(dtype=wp.vec3),
    h_irr: wp.array(dtype=wp.vec3), h_alb: wp.array(dtype=wp.vec3), h_len: wp.array(dtype=float),
    h_pos: wp.array(dtype=wp.vec3), h_nrm: wp.array(dtype=wp.vec3),
    ins: wp.array(dtype=int), to_prev: wp.array(dtype=wp.mat44), prv: wp.array(dtype=wp.vec3),
    p_cam: wp.vec3, p_right: wp.vec3, p_up: wp.vec3, p_fwd: wp.vec3, p_tan: float, has_prev: int,
    c_cam: wp.vec3, c_right: wp.vec3, c_up: wp.vec3, c_fwd: wp.vec3, c_tan: float,
    width: int, height: int, max_history: float, plane_tol: float, spike: float,
    o_irr: wp.array(dtype=wp.vec3), o_alb: wp.array(dtype=wp.vec3), o_len: wp.array(dtype=float),
    o_dem: wp.array(dtype=wp.vec3),
):
    pix = wp.tid()
    x = pos[pix]
    n = nrm[pix]
    a = alb[pix]
    irr = accum[pix] * inv_spp  # radiance: the history keeps radiance and albedo apart (E[c/a] E[a] != E[c])
    if spike > 0.0:  # a lone bright pixel (a hot cache cell, a lucky light sample): cut to spike x its brightest neighbour
        px = pix % width
        py = pix // width
        lmax = float(0.0)
        for k in range(9):
            if k != 4:
                qx = px + k % 3 - 1
                qy = py + k // 3 - 1
                if qx >= 0 and qy >= 0 and qx < width and qy < height:
                    q = qy * width + qx
                    lmax = wp.max(lmax, luma(demod(accum[q] * inv_spp, alb[q])))
        lc = luma(demod(irr, a))
        if lc > spike * lmax and lc > 0.0:
            irr = irr * (spike * lmax / lc)
    hit = wp.length_sq(n) > 0.0
    s_irr = wp.vec3(0.0)
    s_alb = wp.vec3(0.0)
    s_len = float(0.0)
    s_w = float(0.0)
    # FR4: where this point was at the previous frame (a moving field instance carries it), and its normal then
    xp = x
    np_ = n
    if has_prev != 0 and hit:
        k = ins[pix]
        if k == -2:  # FR9 (field_gpu.SHELL_PIX): a posed body's point carries its own previous position; its
            xp = prv[pix]  # normal then is compared as it is now (a turning patch may restart its history)
        if k >= 0:
            m = to_prev[k]
            xp = wp.transform_point(m, x)
            m3 = wp.mat33(m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1], m[2, 2])
            tn = wp.transpose(wp.inverse(m3)) * n  # normals by the inverse transpose (scale and shear too)
            if wp.length(tn) > 0.0:
                np_ = wp.normalize(tn)
    if has_prev != 0:
        v = xp - p_cam
        z = wp.dot(v, p_fwd)
        if z > 0.0:
            aspect = float(height) / float(width)
            sx = wp.dot(v, p_right) / (z * p_tan)
            sy = wp.dot(v, p_up) / (z * p_tan * aspect)
            fx = (sx + 1.0) * 0.5 * float(width) - 0.5
            fy = (1.0 - sy) * 0.5 * float(height) - 0.5
            # the G-buffer point came from a jittered ray: move the pixel centre by the point's motion
            # instead, or a still camera would resample (and blur) its history every frame
            vc = x - c_cam
            zc = wp.dot(vc, c_fwd)
            if zc > 0.0:
                fx = fx - ((wp.dot(vc, c_right) / (zc * c_tan) + 1.0) * 0.5 * float(width) - 0.5 - float(pix % width))
                fy = fy - ((1.0 - wp.dot(vc, c_up) / (zc * c_tan * aspect)) * 0.5 * float(height) - 0.5 - float(pix // width))
            x0 = int(wp.floor(fx))
            y0 = int(wp.floor(fy))
            tx = fx - float(x0)
            ty = fy - float(y0)
            dist = wp.length(v)
            # Catmull-Rom over the 4x4 history texels around the point (bilinear blurs a little more every
            # frame and wipes out fine detail); texels whose surface disagrees are dropped and the rest
            # renormalised; if the middle 2x2 lost any, plain bilinear over the valid ones is used
            wx = cr_weights(tx)
            wy = cr_weights(ty)
            b_w = float(0.0)
            b_irr = wp.vec3(0.0)
            b_alb = wp.vec3(0.0)
            b_len = float(0.0)
            inner_ok = int(1)
            for k in range(16):
                ki = k % 4
                kj = k // 4
                xi = x0 - 1 + ki
                yi = y0 - 1 + kj
                inner = ki >= 1 and ki <= 2 and kj >= 1 and kj <= 2
                ok = int(0)
                q = int(0)
                if xi >= 0 and yi >= 0 and xi < width and yi < height:
                    q = yi * width + xi
                    hn = h_nrm[q]
                    if hit:
                        if wp.length_sq(hn) > 0.0:
                            if wp.dot(hn, np_) > 0.9 and wp.abs(wp.dot(h_pos[q] - xp, np_)) < plane_tol * dist:
                                ok = 1
                    elif wp.length_sq(hn) == 0.0:
                        # sky or a lamp on both frames, and the same one: sky sits at 1e6 along the ray, a
                        # lamp at its hit, so the positions must agree (N8: sky used to take a lamp's history
                        # wherever the lamp had been, and dragged its light across the background)
                        if wp.length(h_pos[q] - x) < UNLIT_TOL * dist:
                            ok = 1
                if ok == 1:
                    w = wx[ki] * wy[kj]
                    s_irr += h_irr[q] * w
                    s_alb += h_alb[q] * w
                    s_len += h_len[q] * w
                    s_w += w
                    if inner:
                        bw = (tx * float(ki - 1) + (1.0 - tx) * float(2 - ki)) * (ty * float(kj - 1) + (1.0 - ty) * float(2 - kj))
                        b_irr += h_irr[q] * bw
                        b_alb += h_alb[q] * bw
                        b_len += h_len[q] * bw
                        b_w += bw
                elif inner:
                    inner_ok = 0
            if inner_ok == 0 or s_w < 0.5:
                s_irr = b_irr
                s_alb = b_alb
                s_len = b_len
                s_w = b_w
    if s_w > 0.01:
        s_irr = wp.max(s_irr / s_w, wp.vec3(0.0))  # Catmull-Rom can ring below zero
        s_alb = wp.max(s_alb / s_w, wp.vec3(0.0))
        s_len = s_len / s_w
        ln = wp.min(s_len + 1.0, max_history)
        t = 1.0 / ln
        o_irr[pix] = s_irr * (1.0 - t) + irr * t
        o_alb[pix] = s_alb * (1.0 - t) + a * t
        o_len[pix] = ln
    else:
        o_irr[pix] = irr
        o_alb[pix] = a
        o_len[pix] = 1.0
    o_dem[pix] = demod(o_irr[pix], o_alb[pix])


@wp.kernel
def atrous_kernel(
    src: wp.array(dtype=wp.vec3), pos: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3),
    hlen: wp.array(dtype=float), cam: wp.vec3, width: int, height: int, step: int,
    sigma_n: float, sigma_p: float, sigma_l: float, dst: wp.array(dtype=wp.vec3),
):
    pix = wp.tid()
    px = pix % width
    py = pix // width
    c = src[pix]
    n = nrm[pix]
    if wp.length_sq(n) == 0.0:
        dst[pix] = c
        return
    x = pos[pix]
    dist = wp.length(x - cam)
    lc = luma(c)
    # luminance stop on the relative difference; a short history = mostly noise: a wider stop
    # (1 / sqrt(frames), like the noise itself)
    sl = sigma_l * wp.sqrt(4.0 / wp.max(hlen[pix], 1.0))
    acc = wp.vec3(0.0)
    wsum = float(0.0)
    for j in range(-2, 3):
        for i in range(-2, 3):
            qx = px + i * step
            qy = py + j * step
            if qx >= 0 and qy >= 0 and qx < width and qy < height:
                q = qy * width + qx
                nq = nrm[q]
                if wp.length_sq(nq) > 0.0:
                    kij = float(1.0)
                    ai = wp.abs(i)
                    aj = wp.abs(j)
                    if ai == 1:
                        kij = kij * 0.25
                    elif ai == 2:
                        kij = kij * 0.0625
                    else:
                        kij = kij * 0.375
                    if aj == 1:
                        kij = kij * 0.25
                    elif aj == 2:
                        kij = kij * 0.0625
                    else:
                        kij = kij * 0.375
                    wn = wp.pow(wp.max(wp.dot(n, nq), 0.0), sigma_n)
                    wpl = wp.abs(wp.dot(pos[q] - x, n)) / (sigma_p * dist * float(step) + 1.0e-9)
                    cq = src[q]
                    lq = luma(cq)
                    wl = wp.abs(lq - lc) / (sl * 0.5 * (wp.abs(lq) + wp.abs(lc)) + 1.0e-6)
                    w = kij * wn * wp.exp(-wpl - wl)
                    acc += cq * w
                    wsum += w
    dst[pix] = acc / wp.max(wsum, 1.0e-12)


@wp.kernel
def clamp_kernel(src: wp.array(dtype=wp.vec3), wide: wp.array(dtype=wp.vec3), k: float, dst: wp.array(dtype=wp.vec3)):
    """Hot spots wider than a pixel (a hot cache cell covers several): light above k x the wide,
    luminance-blind blur around it is cut to that."""
    pix = wp.tid()
    c = src[pix]
    lc = luma(c)
    lw = luma(wide[pix]) * k
    if lc > lw and lc > 0.0:
        c = c * (lw / lc)
    dst[pix] = c


@wp.kernel
def remod_kernel(irr: wp.array(dtype=wp.vec3), alb: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    pix = wp.tid()
    a = alb[pix]
    c = irr[pix]
    out[pix] = wp.vec3(c[0] * (a[0] + ALB_EPS), c[1] * (a[1] + ALB_EPS), c[2] * (a[2] + ALB_EPS))


class Denoiser:
    """Temporal + spatial denoiser for one Renderer's cached frames (``Renderer(cache=True)``).

    Use: ``r.reset(); r.update_cache(); r.render(1); img = dn(r)`` each frame. ``reset()`` drops the
    history (a cut, or a scene edit that moves objects)."""

    def __init__(self, renderer, max_history: int = 8, passes: int | None = None, sigma_n: float = 64.0,
                 sigma_p: float = 0.004, sigma_l: float = 0.5, plane_tol: float = 0.01, feedback: bool = False,
                 spike: float = 0.0, hot: float = 2.0, hot_passes: int = 4):
        """``passes``: a-trous passes; None = by image height (the cache cells and so the structure to
        smooth grow in pixels with resolution: measured best 2 at 135 lines, 4 at 270). N8: ``max_history``
        8 and no ``feedback`` (were 32 and on): the cache under the history keeps changing as the camera
        moves (view-dependent skin light, young entries), and a long, filtered history lags it (CPU 240x135
        worst moving FLIP, old -> new: skin .096 -> .082, lamps .099 -> .078, hybrid .140 -> .133). ``hot``: cut light
        above hot x a wide luminance-blind blur (0 = off). ``spike``: the same against the brightest
        neighbour pixel (0 = off; measured no gain)."""
        if passes is None:
            passes = int(np.clip(round(1.5 * math.log2(max(renderer.height, 1) / 135.0)) + 2, 1, 7))
        if getattr(renderer, "gbuf", None) is None or not renderer.gbuf.on:
            raise ValueError("the denoiser needs a Renderer made with cache=True (it writes the G-buffer)")
        self.r = renderer
        self.max_history, self.passes = float(max_history), int(passes)
        self.sigma_n, self.sigma_p, self.sigma_l = float(sigma_n), float(sigma_p), float(sigma_l)
        self.plane_tol, self.feedback, self.spike = float(plane_tol), bool(feedback), float(spike)
        self.hot, self.hot_passes = float(hot), int(hot_passes)
        dev, npix = renderer.device, renderer.width * renderer.height
        z3 = lambda: wp.zeros(npix, dtype=wp.vec3, device=dev)  # noqa: E731
        self.h_irr, self.h_alb, self.h_pos, self.h_nrm = z3(), z3(), z3(), z3()
        self.o_irr, self.o_alb, self.tmp, self.out, self.dem = z3(), z3(), z3(), z3(), z3()
        self.h_len = wp.zeros(npix, dtype=float, device=dev)
        self.o_len = wp.zeros(npix, dtype=float, device=dev)
        self.prev = None
        # FR4: which field instance each pixel shows and the instances' motion (a renderer without fields: none)
        self._no_ins = wp.full(npix, -1, dtype=int, device=dev)
        self._no_motion = wp.array(np.eye(4, dtype=np.float32)[None], dtype=wp.mat44, device=dev)
        self._no_prv = wp.zeros(npix, dtype=wp.vec3, device=dev)

    def reset(self) -> None:
        self.prev = None

    def __call__(self, readback: bool = True) -> np.ndarray | None:
        r = self.r
        dev, w, h = r.device, r.width, r.height
        npix = w * h
        cam = r.scene.camera
        pos, right, up, fwd = cam.basis()
        tan_half = math.tan(math.radians(cam.fov_deg) / 2)
        g = r.gbuf
        if self.prev is None:
            pc = (wp.vec3(0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec3(0.0, 0.0, 1.0), 1.0, 0)
        else:
            pc = (*self.prev, 1)
        wp.launch(temporal_kernel, dim=npix, device=dev, inputs=[
            r.accum, 1.0 / max(r.samples, 1), g.pos, g.nrm, g.alb, self.h_irr, self.h_alb, self.h_len,
            self.h_pos, self.h_nrm, getattr(g, "ins", self._no_ins), getattr(r, "field_prev", self._no_motion),
            getattr(g, "prv", self._no_prv), *pc, wp.vec3(*pos), wp.vec3(*right), wp.vec3(*up), wp.vec3(*fwd), float(tan_half),
            w, h, self.max_history, self.plane_tol, self.spike, self.o_irr, self.o_alb, self.o_len, self.dem])
        cam_v = wp.vec3(*pos)
        if not self.feedback or self.passes == 0:
            wp.copy(self.h_irr, self.o_irr)
        src, dst = self.dem, self.tmp
        if self.hot > 0.0:  # cut hot spots against a wide blur that ignores luminance, before filtering
            a_, b_ = self.dem, self.tmp
            for i in range(self.hot_passes):
                wp.launch(atrous_kernel, dim=npix, device=dev, inputs=[
                    a_, g.pos, g.nrm, self.o_len, cam_v, w, h, 1 << i, self.sigma_n, self.sigma_p, 1.0e9, b_])
                a_, b_ = b_, (self.out if i == 0 else a_)
            wp.launch(clamp_kernel, dim=npix, device=dev, inputs=[self.dem, a_, self.hot, b_])
            src, dst = b_, (self.tmp if b_ is not self.tmp else self.out)
        for i in range(self.passes):
            wp.launch(atrous_kernel, dim=npix, device=dev, inputs=[
                src, g.pos, g.nrm, self.o_len, cam_v, w, h, 1 << i, self.sigma_n, self.sigma_p, self.sigma_l, dst])
            if i == 0 and self.feedback:  # history keeps the first filtered pass (SVGF-style feedback)
                wp.launch(remod_kernel, dim=npix, device=dev, inputs=[dst, self.o_alb, self.h_irr])
            src, dst = dst, src
        wp.launch(remod_kernel, dim=npix, device=dev, inputs=[src, self.o_alb, self.out])
        wp.copy(self.h_alb, self.o_alb)
        wp.copy(self.h_len, self.o_len)
        wp.copy(self.h_pos, g.pos)
        wp.copy(self.h_nrm, g.nrm)
        self.prev = (wp.vec3(*pos), wp.vec3(*right), wp.vec3(*up), wp.vec3(*fwd), float(tan_half))
        if not readback:
            return None
        return self.out.numpy().reshape(h, w, 3).astype(np.float64)
