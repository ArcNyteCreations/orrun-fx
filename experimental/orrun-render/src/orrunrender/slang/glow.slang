// SPDX-License-Identifier: GPL-3.0-or-later
// Things that glow (orrunrender/glow.py): particles and curves as round cones, and energy surfaces, see-through sheets
// that add light. They sit in a TLAS of their own (R.g_fx_tlas): instance 0 the cones' boxes, 1 the sheets' triangles.

import res;
import sampler;
import strands;
import hole;
import spectral;

static const uint FX_CONES = 0x01;
static const uint FX_SHEETS = 0x02;

// -- particles and curves ----------------------------------------------------------------------------------------------
float4 glow_a(int i) { return float4(R.g_gl_a[i].xyz + R.g_gl_va[i].xyz * (g_time - 0.5), R.g_gl_a[i].w); }
float4 glow_b(int i) { return float4(R.g_gl_b[i].xyz + R.g_gl_vb[i].xyz * (g_time - 0.5), R.g_gl_b[i].w); }
bool glow_shines(int i) { return any(R.g_gl_e[i].xyz > 0.0); }

struct GlowHit
{
    float t;
    int prim;  // -1: none
    float3 normal;
};

// Nearest cone entered before tmax. ``dull``: pass those that shine. ``first``: any will do (shadow rays)
GlowHit glow_trace(float3 o, float3 d, float t_min, float tmax, bool dull, bool first)
{
    GlowHit g;
    g.t = tmax;
    g.prim = -1;
    g.normal = float3(0.0, 0.0, 1.0);
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = 0.0;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(R.g_fx_tlas, RAY_FLAG_NONE, FX_CONES, ray);
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        int i = int(q.CandidatePrimitiveIndex());
        if (dull && glow_shines(i)) continue;
        float4 a = glow_a(i);
        float4 b = glow_b(i);
        float4 r = round_cone_hit(o, d, a.xyz, b.xyz, a.w, b.w);
        if (r.x > t_min && r.x < g.t)
        {
            g.t = r.x;
            g.prim = i;
            g.normal = r.yzw;
            if (first) return g;
            q.CommitProceduralPrimitiveHit(r.x);
        }
    }
    return g;
}

// -- energy surfaces -----------------------------------------------------------------------------------------------------
float en_noise(float3 p, uint k)
{
    float3 f = floor(p);
    int3 i = int3(f);
    f = p - f;
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float s = 0.0;
    for (int n = 0; n < 8; n++)
    {
        int3 o = int3(n & 1, (n >> 1) & 1, n >> 2);
        float3 w = lerp(1.0 - f, f, float3(o));
        s += w.x * w.y * w.z * hole_rnd(i + o, k);
    }
    return s;
}

float en_hexagons(float2 q)
{
    float2 s = float2(1.0, 1.7320508);
    float2 a = q - s * floor(q / s + 0.5);
    float2 b = q - s * (floor(q / s) + 0.5);
    float2 g = abs(dot(a, a) < dot(b, b) ? a : b);
    return 2.0 * max(g.x, 0.5 * g.x + 0.8660254 * g.y);
}

// glow.py pattern(): [0, 1] at p (in units of the scale) on a surface of normal n
float energy_pattern(int kind, float3 p, float3 n, float sharpness, float change, uint seed)
{
    uint k0 = seed * 131u;
    if (kind == 0) return 1.0;
    if (kind == 1)
    {
        float3 w = float3(en_noise(p * 0.7 + float3(0.0, 0.0, change), k0 + 11u), en_noise(p * 0.7 + float3(5.2, change, 1.3), k0 + 12u),
                          en_noise(p * 0.7 + float3(change, 9.1, 2.8), k0 + 13u)) - 0.5;
        float3 q = p + 1.6 * w;
        float s = 0.0, amp = 1.0, tot = 0.0;
        for (int o = 0; o < 4; o++)
        {
            float v = 1.0 - abs(2.0 * en_noise(q + float3(0.0, 0.0, change * (1.0 + 0.5 * float(o))), k0 + uint(o)) - 1.0);
            s += amp * pow(saturate(v), 1.0 + sharpness);
            tot += amp;
            amp *= 0.5;
            q *= 2.07;
        }
        return saturate(s / tot * 1.6);
    }
    if (kind == 2)
    {
        int3 i = int3(floor(p));
        float d1 = 9.0, d2 = 9.0;
        for (int m = 0; m < 27; m++)
        {
            int3 c = i + int3(m % 3 - 1, (m / 3) % 3 - 1, m / 9 - 1);
            float3 r = float3(hole_rnd(c, k0 + 21u), hole_rnd(c, k0 + 22u), hole_rnd(c, k0 + 23u));
            r = 0.5 + 0.4 * sin(6.28318530717959 * (r + change * 0.25));
            float l = length(float3(c) + r - p);
            if (l < d1) { d2 = d1; d1 = l; }
            else d2 = min(d2, l);
        }
        return pow(saturate(1.0 - (d2 - d1)), 2.0 * sharpness);
    }
    float3 w = pow(abs(n), float3(6.0));
    w /= max(w.x + w.y + w.z, 1.0e-9);
    float e = 4.0 * sharpness;
    return w.x * pow(saturate(en_hexagons(p.yz)), e) + w.y * pow(saturate(en_hexagons(p.zx)), e)
         + w.z * pow(saturate(en_hexagons(p.xy)), e);
}

struct EnergyHit
{
    float t;
    int tri;  // -1: none
    float2 uv;
};

EnergyHit energy_trace(float3 o, float3 d, float t_min, float tmax)
{
    EnergyHit e;
    e.t = tmax;
    e.tri = -1;
    e.uv = float2(0.0);
    RayDesc ray;
    ray.Origin = o;
    ray.Direction = d;
    ray.TMin = t_min;
    ray.TMax = tmax;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(R.g_fx_tlas, RAY_FLAG_NONE, FX_SHEETS, ray);
    while (q.Proceed())
    {
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        e.t = q.CommittedRayT();
        e.tri = int(q.CommittedPrimitiveIndex());
        e.uv = q.CommittedTriangleBarycentrics();
    }
    return e;
}

struct EnergyShade
{
    float3 le;    // light added
    float tr;     // what is let through
    float3 bend;  // to add to the direction
    int group;
};

// The sheet at a hit seen along d; ``behind``: how far beyond it the next solid thing is
EnergyShade energy_shade(EnergyHit h, float3 o, float3 d, float behind)
{
    EnergyShade r;
    int4 t = R.g_en_tri[h.tri];
    float3 b = float3(1.0 - h.uv.x - h.uv.y, h.uv.x, h.uv.y);
    float4 va = R.g_en_v[t.x], vb = R.g_en_v[t.y], vc = R.g_en_v[t.z];
    float level = b.x * va.w + b.y * vb.w + b.z * vc.w;
    float3 n = normalize(b.x * R.g_en_n[t.x].xyz + b.y * R.g_en_n[t.y].xyz + b.z * R.g_en_n[t.z].xyz + float3(1.0e-12));
    float3 p = b.x * R.g_en_p[t.x].xyz + b.y * R.g_en_p[t.y].xyz + b.z * R.g_en_p[t.z].xyz;
    int s = t.w * 7;
    float4 c0 = R.g_en_s[s], c1 = R.g_en_s[s + 1], pt = R.g_en_s[s + 2], fl = R.g_en_s[s + 3], mo = R.g_en_s[s + 4], ht = R.g_en_s[s + 5];
    float3 q = (p + fl.xyz) * pt.y;
    uint seed = uint(mo.w);
    float pat = energy_pattern(int(pt.x), q, n, pt.z, ht.w, seed);
    float v = 1.0 - pt.w + pt.w * pat;
    float3 x = o + h.t * d;
    for (int i = 0; i < int(ht.x); i++)
    {
        float4 g0 = R.g_en_hit[2 * (int(ht.y) + i)], g1 = R.g_en_hit[2 * (int(ht.y) + i) + 1];
        float z = (length(x - g0.xyz) - g0.w) / max(g1.x, 1.0e-6);
        v += g1.y * exp(-z * z) * (0.35 + 0.65 * pat);
    }
    float cv = abs(dot(n, d));
    float rim = fl.w * pow(1.0 - min(cv, 1.0), mo.x);
    float touch = ht.z > 0.0 ? 4.0 * exp(-behind / ht.z) : 0.0;
    float lit = level * (v * (1.0 + rim) + touch);
    r.le = lerp(c0.xyz, c1.xyz, saturate(pat + touch)) * (c0.w * lit);
    r.tr = 1.0 - c1.w * saturate(lit);
    r.group = int(mo.z);
    r.bend = float3(0.0);
    if (mo.y != 0.0)
    {
        float3 g = float3(en_noise(q * 1.7, seed * 131u + 41u), en_noise(q * 1.7 + 7.3, seed * 131u + 42u),
                          en_noise(q * 1.7 + 3.9, seed * 131u + 43u)) - 0.5;
        // a wobble that follows the pattern, and a pull outwards at the rim, as a thick lens has
        g = 2.0 * g + n * (dot(n, d) > 0.0 ? -1.0 : 1.0) * (1.0 - cv) * 0.7;
        r.bend = (g - d * dot(g, d)) * (mo.y * min(level, 1.0));
    }
    float lens = R.g_en_s[s + 6].x;
    if (lens != 0.0)
    {
        // towards the axis of a tube or the middle of a ball: m points out from it and is 0 there and 1 at the outline.
        // m (1 - m^2) is 0 at both, so the picture has no seam where the lens ends; both walls do half each (0.385: its peak)
        float3 m = n - d * dot(n, d);
        r.bend -= m * ((1.0 - min(dot(m, m), 1.0)) * (0.5 / 0.3849) * lens * min(level, 1.0));
    }
    return r;
}

// An RGB reflectance at the path's wavelengths: the uplifted primaries' spectra in its mix (as rgb_emit4, no light)
float4 rgb_refl4(float3 c, float4 lam)
{
    float3 dc = float3(dot(R.g_sp[3].xyz, c), dot(R.g_sp[4].xyz, c), dot(R.g_sp[5].xyz, c));
    return clamp(refl4(R.g_sp[0].xyz, lam) * dc.x + refl4(R.g_sp[1].xyz, lam) * dc.y + refl4(R.g_sp[2].xyz, lam) * dc.z,
                 float4(0.0), float4(1.0));
}
