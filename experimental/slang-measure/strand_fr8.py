"""FR8's ray-relative round-cone hit (copied verbatim from PR 406, branch claude/project-thread-p9aimc,
experimental/orrun-render/src/orrunrender/strands.py) so this measurement traces the hair code that will ship,
not main's old capsule_hit."""

import warp as wp

@wp.func
def round_cone_sdf(x: wp.vec3, pa: wp.vec3, pb: wp.vec3, ra: float, rb: float) -> float:
    """Signed distance to the round cone (Quilez's exact form)."""
    ba = pb - pa
    l2 = wp.dot(ba, ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    if l2 <= 0.0 or a2 <= 0.0:
        return wp.min(wp.length(x - pa) - ra, wp.length(x - pb) - rb)
    il2 = 1.0 / l2
    pa_ = x - pa
    y = wp.dot(pa_, ba)
    z = y - l2
    xv = pa_ * l2 - ba * y
    x2 = wp.dot(xv, xv)
    y2 = y * y * l2
    z2 = z * z * l2
    k = wp.sign(rr) * rr * rr * x2
    if wp.sign(z) * a2 * z2 > k:
        return wp.sqrt(x2 + z2) * il2 - rb
    if wp.sign(y) * a2 * y2 < k:
        return wp.sqrt(x2 + y2) * il2 - ra
    return (wp.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra


@wp.func
def round_cone_hit(o: wp.vec3, d: wp.vec3, pa: wp.vec3, pb: wp.vec3, ra: float, rb: float) -> wp.vec4:
    """Entering hit of a unit-direction ray with the round cone (spheres ra at pa, rb at pb and the cone tangent
    to both): (t, outward normal); t < 0 for a miss or when the ray starts inside. The ray is first moved to
    the point nearest the piece's middle, so the quadratic keeps its precision for fibres far thinner than
    their distance to the ray's origin."""
    mid = 0.5 * (pa + pb)
    reach = 0.5 * wp.length(pb - pa) + wp.max(ra, rb)
    if wp.length_sq(o - mid) <= reach * reach:  # near enough for the distance to be exact in float32
        if round_cone_sdf(o, pa, pb, ra, rb) <= 0.0:
            return wp.vec4(-1.0, 0.0, 0.0, 0.0)  # starts inside: a convex piece can't be entered
    t0 = wp.dot(mid - o, d)
    oo = o + t0 * d
    ba = pb - pa
    oa = oo - pa
    ob = oo - pb
    rr = ra - rb
    m0 = wp.dot(ba, ba)
    m1 = wp.dot(ba, oa)
    m2 = wp.dot(ba, d)
    m3 = wp.dot(d, oa)
    m5 = wp.dot(oa, oa)
    m6 = wp.dot(ob, d)
    m7 = wp.dot(ob, ob)
    d2 = m0 - rr * rr
    nrm = wp.vec3(0.0)
    if d2 > 1.0e-12 * m0 and m0 > 0.0:
        k2 = d2 - m2 * m2
        k1 = d2 * m3 - m1 * m2 + m2 * rr * ra
        k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0 - m0 * ra * ra
        if wp.abs(k2) > 1.0e-12 * d2:  # k2 < 0: the ray is steeper than the cone (iq: same roots)
            h = k1 * k1 - k0 * k2
            if h < 0.0:
                return wp.vec4(-1.0, 0.0, 0.0, 0.0)
            t = (-wp.sqrt(h) - k1) / k2
            y = m1 - ra * rr + t * m2
            if y > 0.0 and y < d2:
                n = d2 * (oa + t * d) - ba * y
                ln = wp.length(n)
                if ln > 0.0:
                    nrm = n / ln
                else:
                    nrm = -d
                if t + t0 > 0.0:
                    return wp.vec4(t + t0, nrm[0], nrm[1], nrm[2])
                # the side is entered behind the origin: it starts inside (or past) the piece, which is convex
                return wp.vec4(-1.0, 0.0, 0.0, 0.0)
    # the end spheres
    h1 = m3 * m3 - m5 + ra * ra
    h2 = m6 * m6 - m7 + rb * rb
    tb = float(1.0e30)
    if h1 > 0.0:
        t = -m3 - wp.sqrt(h1)
        if t + t0 > 0.0:
            tb = t
            nrm = (oa + t * d) / ra
    if h2 > 0.0:
        t = -m6 - wp.sqrt(h2)
        if t + t0 > 0.0 and t < tb:
            tb = t
            nrm = (ob + t * d) / rb
    if tb < 1.0e29:
        # a sphere hit inside the cone's side is not on the surface (the side's own root was rejected above)
        return wp.vec4(tb + t0, nrm[0], nrm[1], nrm[2])
    return wp.vec4(-1.0, 0.0, 0.0, 0.0)

