// SPDX-License-Identifier: GPL-3.0-or-later
// Bounding volume hierarchies for the sims (Warp's wp.Bvh / wp.Mesh queries): a linear BVH (Karras 2012) built
// and refitted on the GPU by bvh_build.slang (simkit.prims.Bvh / Mesh), deterministic (integer sort, exact
// min/max). Queries, ported from warp/native/bvh.h, mesh.h, intersect.h (Apache-2.0, NVIDIA):
//     BvhQuery q = bvh_query_aabb(bvh, lo, hi); int k; while (q.next(k)) { ... }   // candidate set, any order
//     mesh_query_point_no_sign / mesh_query_point_sign_normal / mesh_query_ray     // closest point, sign, ray
// Layout: internal nodes 0 .. n-2 (root 0), leaves n-1 .. 2n-2 (leaf n-1+i holds sorted primitive i); with one
// primitive the root is the leaf 0. Kernels reach a Bvh or Mesh through a pointer (push constants hold scalars
// and addresses only).
module bvh;

public static const int BVH_STACK = 64;

public struct Bvh
{
    public float4* lo;     // 2n-1 node boxes
    public float4* hi;
    public int* left;      // n-1 internal nodes: children
    public int* right;
    public int* parent;    // 2n-1
    public int* prim;      // n leaves: primitive of sorted leaf i
    public int n;
    public int pad;
};

public struct Mesh
{
    public Bvh bvh;
    public float* points;  // float3 packed
    public int* indices;   // 3 per triangle
    public float average_edge_length;
    public int pad;
};

public bool bvh_is_leaf(Bvh b, int node) { return node >= b.n - 1; }
public int bvh_root(Bvh b) { return b.n > 1 ? 0 : 0; }
public int bvh_leaf_prim(Bvh b, int node) { return b.prim[node - (b.n - 1)]; }

bool overlap(float3 alo, float3 ahi, float3 blo, float3 bhi) { return all(alo <= bhi) && all(blo <= ahi); }

// --- AABB query: every primitive whose box overlaps [lo, hi] -------------------------------------------------
public struct BvhQuery
{
    Bvh b;
    float3 lo, hi;
    int stack[BVH_STACK];
    int count;

    // written without returns inside the loop (lavapipe faults on loops left by return from diverged lanes)
    public [mutating] bool next(out int index)
    {
        index = -1;
        bool found = false;
        while (!found && count > 0)
        {
            count -= 1;
            int node = stack[count];
            if (overlap(b.lo[node].xyz, b.hi[node].xyz, lo, hi))
            {
                if (bvh_is_leaf(b, node))
                {
                    index = bvh_leaf_prim(b, node);
                    found = true;
                }
                else if (count + 2 <= BVH_STACK)
                {
                    stack[count] = b.right[node];
                    stack[count + 1] = b.left[node];
                    count += 2;
                }
            }
        }
        return found;
    }
};

public BvhQuery bvh_query_aabb(Bvh b, float3 lo, float3 hi)
{
    BvhQuery q;
    q.b = b;
    q.lo = lo;
    q.hi = hi;
    q.stack[0] = 0;
    q.count = b.n > 0 ? 1 : 0;
    return q;
}

// --- triangle helpers (warp/native/intersect.h) --------------------------------------------------------------
public float2 closest_point_to_triangle(float3 a, float3 b, float3 c, float3 p)
{
    float3 ab = b - a, ac = c - a, ap = p - a;
    float u = 0.0, v = 0.0, w = 0.0;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    float vc = d1 * d4 - d3 * d2;
    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    float vb = d5 * d2 - d1 * d6;
    float va = d3 * d6 - d5 * d4;
    if (d1 <= 0.0 && d2 <= 0.0) { v = 0.0; w = 0.0; }
    else if (d3 >= 0.0 && d4 <= d3) { v = 1.0; w = 0.0; }
    else if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { v = d1 / (d1 - d3); w = 0.0; }
    else if (d6 >= 0.0 && d5 <= d6) { v = 0.0; w = 1.0; }
    else if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { v = 0.0; w = d2 / (d2 - d6); }
    else if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) { w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); v = 1.0 - w; }
    else { float denom = 1.0 / (va + vb + vc); v = vb * denom; w = vc * denom; }
    u = 1.0 - v - w;
    return float2(u, v);
}

// closest points between segments p1-q1 and p2-q2: (s, t, squared distance)
public float3 closest_point_edge_edge(float3 p1, float3 q1, float3 p2, float3 q2, float eps)
{
    float3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    float s = 0.0, t = 0.0;
    if (a <= eps && e <= eps) { s = 0.0; t = 0.0; }
    else if (a <= eps) { s = 0.0; t = clamp(f / e, 0.0, 1.0); }
    else
    {
        float c = dot(d1, r);
        if (e <= eps) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
        else
        {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            s = denom != 0.0 ? clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
            float tnom = b * s + f;
            if (tnom < 0.0) { t = 0.0; s = clamp(-c / a, 0.0, 1.0); }
            else if (tnom > e) { t = 1.0; s = clamp((b - c) / a, 0.0, 1.0); }
            else t = tnom / e;
        }
    }
    float3 d = (p1 + d1 * s) - (p2 + d2 * t);
    return float3(s, t, dot(d, d));
}

float diff_product(float a, float b, float c, float d)
{
    float cd = c * d;
    float diff = fma(a, b, -cd);
    float err = fma(-c, d, cd);
    return diff + err;
}

int max_dim(float3 a)
{
    float3 v = abs(a);
    int k = 0;
    float m = v.x;
    if (v.y > m) { k = 1; m = v.y; }
    if (v.z > m) k = 2;
    return k;
}

// Woop et al. watertight ray/triangle test; returns (t, u, v, sign of det) in ``hit`` when it hits
public bool intersect_ray_tri_woop(float3 p, float3 dir, float3 a, float3 b, float3 c, out float4 hit)
{
    hit = float4(0.0);
    int kz = max_dim(dir);
    int kx = kz + 1; if (kx == 3) kx = 0;
    int ky = kx + 1; if (ky == 3) ky = 0;
    if (dir[kz] < 0.0) { int tmp = kx; kx = ky; ky = tmp; }
    float Sx = dir[kx] / dir[kz], Sy = dir[ky] / dir[kz], Sz = 1.0 / dir[kz];
    float3 A = a - p, B = b - p, C = c - p;
    float Ax = A[kx] - Sx * A[kz], Ay = A[ky] - Sy * A[kz];
    float Bx = B[kx] - Sx * B[kz], By = B[ky] - Sy * B[kz];
    float Cx = C[kx] - Sx * C[kz], Cy = C[ky] - Sy * C[kz];
    float U = diff_product(Cx, By, Cy, Bx);
    float V = diff_product(Ax, Cy, Ay, Cx);
    float W = diff_product(Bx, Ay, By, Ax);
    if (U == 0.0 || V == 0.0 || W == 0.0)
    {
        U = float(double(Cx) * double(By) - double(Cy) * double(Bx));
        V = float(double(Ax) * double(Cy) - double(Ay) * double(Cx));
        W = float(double(Bx) * double(Ay) - double(By) * double(Ax));
    }
    bool ok = !((U < 0.0 || V < 0.0 || W < 0.0) && (U > 0.0 || V > 0.0 || W > 0.0));
    float det = U + V + W;
    ok = ok && det != 0.0;
    float T = U * (Sz * A[kz]) + V * (Sz * B[kz]) + W * (Sz * C[kz]);
    ok = ok && asfloat(asuint(T) ^ (asuint(det) & 0x80000000u)) >= 0.0;
    if (ok)
    {
        float r = 1.0 / det;
        hit = float4(T * r, U * r, V * r, det);
    }
    return ok;
}

float dist_aabb_sq(float3 p, float3 lo, float3 hi)
{
    float3 d = min(hi, max(lo, p)) - p;
    return d.x * d.x + d.y * d.y + d.z * d.z;
}

float3 mesh_point(Mesh m, int i) { return float3(m.points[3 * i], m.points[3 * i + 1], m.points[3 * i + 2]); }

public struct MeshPointHit
{
    public bool hit;
    public int face;
    public float u, v;     // barycentrics of vertices 0 and 1 (Warp's convention)
    public float sign;     // +1 outside, -1 inside (sign_normal only)
};

// closest point within max_dist (wp.mesh_query_point_no_sign)
public MeshPointHit mesh_query_point_no_sign(Mesh m, float3 point, float max_dist)
{
    MeshPointHit r;
    r.hit = false; r.face = -1; r.u = 0.0; r.v = 0.0; r.sign = 1.0;
    float min_dist_sq = max_dist * max_dist;
    int stack[BVH_STACK];
    int count = m.bvh.n > 0 ? 1 : 0;
    stack[0] = 0;
    while (count > 0)
    {
        count -= 1;
        int node = stack[count];
        if (dist_aabb_sq(point, m.bvh.lo[node].xyz, m.bvh.hi[node].xyz) < min_dist_sq)
        {
            if (bvh_is_leaf(m.bvh, node))
            {
                int f = bvh_leaf_prim(m.bvh, node);
                float3 p = mesh_point(m, m.indices[3 * f]), q = mesh_point(m, m.indices[3 * f + 1]),
                       s = mesh_point(m, m.indices[3 * f + 2]);
                float2 bc = closest_point_to_triangle(p, q, s, point);
                float3 c = bc.x * p + bc.y * q + (1.0 - bc.x - bc.y) * s;
                float3 d = c - point;
                float dsq = dot(d, d);
                if (dsq < min_dist_sq)
                {
                    min_dist_sq = dsq;
                    r.hit = true; r.face = f; r.u = bc.x; r.v = bc.y;
                }
            }
            else if (count + 2 <= BVH_STACK)
            {
                int l = m.bvh.left[node], rr = m.bvh.right[node];
                float dl = dist_aabb_sq(point, m.bvh.lo[l].xyz, m.bvh.hi[l].xyz);
                float dr = dist_aabb_sq(point, m.bvh.lo[rr].xyz, m.bvh.hi[rr].xyz);
                // nearer child on top
                stack[count] = dl < dr ? rr : l;
                stack[count + 1] = dl < dr ? l : rr;
                count += 2;
            }
        }
    }
    return r;
}

float3 safe_normalize(float3 a) { float l = length(a); return l > 0.0 ? a / l : float3(0.0); }

// closest point within max_dist, inside/outside from the angle-weighted pseudo-normal of the closest feature
// (wp.mesh_query_point_sign_normal; ``epsilon`` relative to the average edge length)
public MeshPointHit mesh_query_point_sign_normal(Mesh m, float3 point, float max_dist, float epsilon = 1e-3)
{
    MeshPointHit r;
    r.hit = false; r.face = -1; r.u = 0.0; r.v = 0.0; r.sign = 1.0;
    float min_dist = max_dist;
    float min_v = 0.0, min_w = 0.0;
    int min_face = -1;
    float3 acc = float3(0.0);
    float eps = m.average_edge_length * epsilon;
    float eps_sq = eps * eps;
    int stack[BVH_STACK];
    int count = m.bvh.n > 0 ? 1 : 0;
    stack[0] = 0;
    while (count > 0)
    {
        count -= 1;
        int node = stack[count];
        float reach = (min_dist + eps) * (min_dist + eps);
        if (dist_aabb_sq(point, m.bvh.lo[node].xyz, m.bvh.hi[node].xyz) > reach) continue;
        if (bvh_is_leaf(m.bvh, node))
        {
            int f = bvh_leaf_prim(m.bvh, node);
            float3 p = mesh_point(m, m.indices[3 * f]), q = mesh_point(m, m.indices[3 * f + 1]),
                   s = mesh_point(m, m.indices[3 * f + 2]);
            float3 e0 = q - p, e1 = s - p, e2 = s - q;
            float3 nrm = cross(e0, e1);
            float e0sq = dot(e0, e0), e1sq = dot(e1, e1), e2sq = dot(e2, e2);
            if (length(nrm) / (e0sq + e1sq + e2sq) < 1.e-6) continue;  // sliver
            float2 bc = closest_point_to_triangle(p, q, s, point);
            float u = bc.x, v = bc.y, w = 1.0 - u - v;
            float3 c = u * p + v * q + w * s;
            float3 dd = c - point;
            float dist = sqrt(dot(dd, dd));
            if (dist < min_dist + eps)
            {
                float3 cp = c - p, cq = c - q, cr = c - s;
                float lcp = dot(cp, cp), lcq = dot(cq, cq), lcr = dot(cr, cr);
                float weight;
                if (lcp < eps_sq) weight = acos(dot(safe_normalize(e0), safe_normalize(e1)));
                else if (lcq < eps_sq) weight = acos(dot(safe_normalize(e2), safe_normalize(-e0)));
                else if (lcr < eps_sq) weight = acos(dot(safe_normalize(-e1), safe_normalize(-e2)));
                else
                {
                    float e0cp = dot(e0, cp), e2cq = dot(e2, cq), e1cp = dot(e1, cp);
                    bool edge = (lcp * e0sq - e0cp * e0cp < eps_sq * e0sq) || (lcq * e2sq - e2cq * e2cq < eps_sq * e2sq)
                                || (lcp * e1sq - e1cp * e1cp < eps_sq * e1sq);
                    weight = edge ? 3.14159265359 : 2.0 * 3.14159265359;
                }
                if (dist > min_dist - eps)
                {
                    acc += weight * safe_normalize(nrm);
                    if (dist < min_dist) { min_dist = dist; min_v = v; min_w = w; min_face = f; }
                }
                else
                {
                    min_dist = dist; min_v = v; min_w = w; min_face = f;
                    acc = weight * safe_normalize(nrm);
                }
            }
        }
        else if (count + 2 <= BVH_STACK)
        {
            int l = m.bvh.left[node], rr = m.bvh.right[node];
            float dl = dist_aabb_sq(point, m.bvh.lo[l].xyz, m.bvh.hi[l].xyz);
            float dr = dist_aabb_sq(point, m.bvh.lo[rr].xyz, m.bvh.hi[rr].xyz);
            int far = dl < dr ? rr : l, near = dl < dr ? l : rr;
            float dfar = dl < dr ? dr : dl, dnear = dl < dr ? dl : dr;
            float reach2 = (min_dist + eps) * (min_dist + eps);
            if (dfar < reach2) { stack[count] = far; count += 1; }
            if (dnear < reach2) { stack[count] = near; count += 1; }
        }
    }
    if (min_dist < max_dist && min_face >= 0)
    {
        r.hit = true;
        r.face = min_face;
        r.u = 1.0 - min_v - min_w;
        r.v = min_v;
        float3 p = mesh_point(m, m.indices[3 * min_face]), q = mesh_point(m, m.indices[3 * min_face + 1]),
               s = mesh_point(m, m.indices[3 * min_face + 2]);
        float3 cpt = p * r.u + q * r.v + s * min_w;
        r.sign = dot(acc, point - cpt) > 0.0 ? 1.0 : -1.0;
    }
    return r;
}

public struct MeshRayHit
{
    public bool hit;
    public float t, u, v, sign;
    public float3 normal;
    public int face;
};

float ray_box(float3 o, float3 rcp, float3 lo, float3 hi, float tmax)
{
    float3 t0 = (lo - o) * rcp, t1 = (hi - o) * rcp;
    float3 tn = min(t0, t1), tf = max(t0, t1);
    float a = max(max(tn.x, tn.y), max(tn.z, 0.0));
    float b = min(min(tf.x, tf.y), min(tf.z, tmax));
    return a <= b ? a : -1.0;
}

// first hit along start + t dir, t in [0, max_t) (wp.mesh_query_ray)
public MeshRayHit mesh_query_ray(Mesh m, float3 start, float3 dir, float max_t)
{
    MeshRayHit r;
    r.hit = false; r.t = max_t; r.u = 0.0; r.v = 0.0; r.sign = 1.0; r.normal = float3(0.0); r.face = -1;
    float3 sd = float3(dir.x == 0.0 ? 1.0e-20 : dir.x, dir.y == 0.0 ? 1.0e-20 : dir.y, dir.z == 0.0 ? 1.0e-20 : dir.z);
    float3 rcp = 1.0 / sd;
    int stack[BVH_STACK];
    int count = m.bvh.n > 0 ? 1 : 0;
    stack[0] = 0;
    while (count > 0)
    {
        count -= 1;
        int node = stack[count];
        if (ray_box(start, rcp, m.bvh.lo[node].xyz, m.bvh.hi[node].xyz, r.t) < 0.0) continue;
        if (bvh_is_leaf(m.bvh, node))
        {
            int f = bvh_leaf_prim(m.bvh, node);
            float3 p = mesh_point(m, m.indices[3 * f]), q = mesh_point(m, m.indices[3 * f + 1]),
                   s = mesh_point(m, m.indices[3 * f + 2]);
            float4 h;
            if (intersect_ray_tri_woop(start, dir, p, q, s, h) && h.x < r.t && h.x >= 0.0)
            {
                r.hit = true; r.t = h.x; r.u = h.y; r.v = h.z; r.sign = h.w; r.face = f;
                r.normal = cross(q - p, s - p);
            }
        }
        else if (count + 2 <= BVH_STACK)
        {
            int l = m.bvh.left[node], rr = m.bvh.right[node];
            float tl = ray_box(start, rcp, m.bvh.lo[l].xyz, m.bvh.hi[l].xyz, r.t);
            float tr = ray_box(start, rcp, m.bvh.lo[rr].xyz, m.bvh.hi[rr].xyz, r.t);
            bool lfirst = tr < 0.0 || (tl >= 0.0 && tl <= tr);
            stack[count] = lfirst ? rr : l;
            stack[count + 1] = lfirst ? l : rr;
            count += 2;
        }
    }
    return r;
}
