// SPDX-License-Identifier: GPL-3.0-or-later
// Fibre growth on the GPU (hair H3b), one thread per fibre: the same groom field as hair/field.py, ported from
// the Warp kernel it replaced (grow_wp.py, now gone). The skin is a simkit Mesh (bvh.slang: exact closest point);
// the normal is the skin's smooth vertex normal at the closest point and the distance is measured along it, as
// the numpy path (MeshSurface.query) does, so past an open edge sideways offset is not counted as depth.
import bvh;

struct Strokes
{
    float* seg_a; float* seg_b;      // float3 packed segment ends
    int* start;                      // nstrokes + 1
    float* radius; float* strength; int* part;
    float* lo; float* hi;            // float3 packed padded boxes
    int n; int pad;
};

struct Grow
{
    Mesh* mesh; float* vn; int* tri;
    float* root; float* step; float* lift; float* vol; float* gap;
    float* x_in;                     // push: points in
    float* out; float* nrm;
    Strokes* strokes;
    float4 flow;                     // xyz flow, w gravity
    float4 flow2;
    int n; int npts; int straight; int base;  // base: first item of this dispatch (batches)
};

[[vk::push_constant]] ConstantBuffer<Grow> pc;

float3 ld3(float* a, int i) { return float3(a[3 * i], a[3 * i + 1], a[3 * i + 2]); }
void st3(float* a, int i, float3 v) { a[3 * i] = v.x; a[3 * i + 1] = v.y; a[3 * i + 2] = v.z; }
float3 unit(float3 v) { float n = length(v); return n > 1.0e-12 ? v / n : v; }
float3 proj(float3 v, float3 n) { return v - dot(v, n) * n; }

// (signed distance along the smooth normal, normal)
float4 query(float3 x)
{
    Mesh m = *pc.mesh;
    MeshPointHit q = mesh_query_point_no_sign(m, x, 1.0e6);
    int f = max(q.face, 0);
    int a = pc.tri[3 * f], b = pc.tri[3 * f + 1], c = pc.tri[3 * f + 2];
    float3 pa = ld3(m.points, a), pb = ld3(m.points, b), pcc = ld3(m.points, c);
    float3 cp = q.u * pa + q.v * pb + (1.0 - q.u - q.v) * pcc;
    float3 n = unit(q.u * ld3(pc.vn, a) + q.v * ld3(pc.vn, b) + (1.0 - q.u - q.v) * ld3(pc.vn, c));
    return float4(dot(x - cp, n), n);
}

float3 direction(float3 x, float4 dq, float lift, float vol)
{
    float d = dq.x;
    float3 n = dq.yzw;
    float3 flow = pc.flow.xyz, flow2 = pc.flow2.xyz;
    float gravity = pc.flow.w;
    float3 t0 = proj(flow, n);
    float m = length(t0);
    float3 t2 = unit(proj(flow2, n));
    float a = clamp(m / 0.35, 0.0, 1.0);
    float3 t = unit(a * unit(t0) + (1.0 - a) * t2);
    Strokes S = *pc.strokes;
    for (int s = 0; s < S.n; s++)
    {
        float3 lo = ld3(S.lo, s), hi = ld3(S.hi, s);
        if (any(x < lo) || any(x > hi)) continue;
        float best = 1.0e30;
        int bi = -1;
        float3 bc = float3(0.0);
        for (int k = S.start[s]; k < S.start[s + 1]; k++)
        {
            float3 pa = ld3(S.seg_a, k);
            float3 ab = ld3(S.seg_b, k) - pa;
            float ll = max(dot(ab, ab), 1.0e-12);
            float u = clamp(dot(x - pa, ab) / ll, 0.0, 1.0);
            float3 c = pa + u * ab;
            float dd = length(x - c);
            if (dd < best) { best = dd; bi = k; bc = c; }
        }
        float r = S.radius[s];
        if (best >= 1.15 * r) continue;
        if (S.part[s] != 0)
        {
            float3 away = unit(proj(x - bc, n));
            float w = clamp(2.0 - 2.0 * best / r, 0.0, 1.0);
            w = S.strength[s] * w * w * (3.0 - 2.0 * w);
            t = unit((1.0 - w) * t + w * away);
        }
        else
        {
            float3 along = unit(proj(ld3(S.seg_b, bi) - ld3(S.seg_a, bi), n));
            float q = clamp(best / r, 0.0, 1.0);
            float w = S.strength[s] * (1.0 - q) * (1.0 - q) * (1.0 - q) * (1.0 - q) * (4.0 * q + 1.0);
            t = unit((1.0 - w) * t + w * along);
        }
    }
    float rise = 0.0;
    float safe = 1.0;
    if (vol > 0.0) { safe = vol; rise = clamp(1.0 - max(d, 0.0) / vol, 0.0, 1.0); }
    else if (d <= 0.0) rise = 1.0;
    float ang = radians(lift) * rise;
    float3 o = cos(ang) * t + sin(ang) * n;
    if (gravity > 0.0 && vol > 0.0)
    {
        float3 g = unit(flow);
        float over = clamp(dot(n, g) / 0.25, 0.0, 1.0);
        float far = clamp((d - 1.5 * safe) / (1.5 * safe), 0.0, 1.0);
        float hang = gravity * max(over, far);
        o = (1.0 - hang) * o + hang * g;
    }
    return unit(o);
}

// moved out to gap off the skin (up to 4 corrections); dq is the query at the result
float3 push_out(float3 x, float gap, out float4 dq)
{
    dq = query(x);
    float3 y = x;
    for (int it = 0; it < 4; it++)
    {
        float deficit = gap - dq.x;
        if (deficit <= 1.0e-7) break;
        y = y + deficit * dq.yzw;
        dq = query(y);
    }
    return y;
}

[shader("compute")][numthreads(64, 1, 1)]
void grow_main(uint3 tid: SV_DispatchThreadID)
{
    int f = int(tid.x) + pc.base;
    if (f >= pc.n) return;
    int npts = pc.npts;
    float3 x = ld3(pc.root, f);
    st3(pc.out, f * npts, x);
    float h = pc.step[f];
    float4 dq = query(x);
    float3 rd = float3(0.0);
    bool have = false;
    for (int i = 1; i < npts; i++)
    {
        float3 dirn = rd;
        if (pc.straight == 0 || !have)
        {
            float3 k1 = direction(x, dq, pc.lift[f], pc.vol[f]);
            float4 qm;
            float3 mid = push_out(x + 0.5 * h * k1, pc.gap[i - 1], qm);
            dirn = direction(mid, qm, pc.lift[f], pc.vol[f]);
            if (!have) { rd = dirn; have = true; }
        }
        x = push_out(x + h * dirn, pc.gap[i], dq);
        st3(pc.out, f * npts + i, x);
    }
}

[shader("compute")][numthreads(64, 1, 1)]
void push_main(uint3 tid: SV_DispatchThreadID)
{
    int i = int(tid.x) + pc.base;
    if (i >= pc.n) return;
    float4 dq;
    float3 y = push_out(ld3(pc.x_in, i), pc.gap[i], dq);
    st3(pc.out, i, y);
    st3(pc.nrm, i, dq.yzw);
}
