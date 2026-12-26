// SPDX-License-Identifier: GPL-3.0-or-later
// Things of several solids that never come apart (rigid/settle.py): after each substep the solids of one go back to their
// places in it, with the momentum and the spin they have together. Bonds alone let a heavy and a light solid work against each
// other until the thing jumps. In doubles: masses and inertias of small things lie far apart.
#include "rigid.slang"

struct Whole
{
    int* first;  // where each thing's solids start, and one past the last
    double* solid;  // SOLID numbers a solid
    float* calm;  // [0]: what slow things keep of their speed in a substep
    int count;
};
static const int SOLID = 20;  // its share of the mass, place in the thing (3), inertia about its middle (6), turn weight (6), reach, spare (3)

double3 place(double* a) { return double3(a[1], a[2], a[3]); }
double3x3 sym(double* a) { return double3x3(a[0], a[1], a[2], a[1], a[3], a[4], a[2], a[4], a[5]); }

double3x3 turn(double4 q)
{
    double x = q.x, y = q.y, z = q.z, w = q.w;
    return double3x3(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y));
}

double3 cross3(double3 a, double3 b) { return double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
double dot3(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double3x3 outer(double3 a, double3 b) { return double3x3(a.x * b, a.y * b, a.z * b); }

double3 solve(double3x3 m, double3 b)
{
    double3 c0 = double3(m[0][0], m[1][0], m[2][0]), c1 = double3(m[0][1], m[1][1], m[2][1]), c2 = double3(m[0][2], m[1][2], m[2][2]);
    double3 k = cross3(c1, c2);
    double d = dot3(c0, k);
    if (abs(d) < 1.0e-30) return double3(0, 0, 0);
    return double3(dot3(b, k), dot3(c0, cross3(b, c2)), dot3(c0, cross3(c1, b))) / d;
}

[shader("compute")][numthreads(1, 1, 1)]
void rb_whole(uint3 tid: SV_DispatchThreadID)
{
    Rigid* s = pc.s;
    Whole* g = (Whole*)(uint64_t(uint(pc.a)) | (uint64_t(uint(pc.b)) << 32));
    int t = int(tid.x);
    if (t >= g.count) return;
    int from = g.first[t], to = g.first[t + 1];
    if (to - from > 1)
    {
        // places relative to the first solid: far from the origin a float has too few digits
        double3 o = double3(ld3(s.x, from)), low = double3(ld3(s.lo, from));
        double3 c = double3(0, 0, 0), vc = double3(0, 0, 0);
        for (int i = from; i < to; ++i)
        {
            double m = g.solid[SOLID * i];
            c += m * ((double3(ld3(s.x, i)) - o) + (double3(ld3(s.lo, i)) - low));
            vc += m * double3(at3(s.v + 6 * i));
        }
        // the turn that fits both where the solids are and how each is turned, the heavier ones first
        double3x3 A = double3x3(0, 0, 0, 0, 0, 0, 0, 0, 0);
        double weight = 0;
        int big = from;
        for (int i = from; i < to; ++i)
        {
            double* a = g.solid + SOLID * i;
            double3 r = (double3(ld3(s.x, i)) - o) + (double3(ld3(s.lo, i)) - low) - c;
            double3x3 W = sym(a + 10);
            A += a[0] * outer(r, place(a)) + mul(turn(normalize(double4(ld4(s.q, i)))), W);
            weight += a[0] * dot3(place(a), place(a)) + W[0][0] + W[1][1] + W[2][2];
            if (a[0] > g.solid[SOLID * big]) big = i;
        }
        A *= 1.0 / max(weight, 1.0e-30);
        double4 q = normalize(double4(ld4(s.q, big)));
        for (int n = 0; n < 24; ++n)  // (Mueller et al. 2016: turn towards the axes of A until nothing pulls any more)
        {
            double3x3 R = turn(q);
            double3 pull = double3(0, 0, 0);
            double along = 0;
            for (int k = 0; k < 3; ++k)
            {
                double3 rk = double3(R[0][k], R[1][k], R[2][k]), ak = double3(A[0][k], A[1][k], A[2][k]);
                pull += cross3(rk, ak);
                along += dot3(rk, ak);
            }
            double3 w = pull / (abs(along) + 1.0e-12);
            if (dot3(w, w) < 1.0e-22) break;
            double4 d = double4(0.5 * w, 1.0);
            q = normalize(double4(d.w * q.xyz + q.w * d.xyz + cross3(d.xyz, q.xyz), d.w * q.w - dot3(d.xyz, q.xyz)));
        }
        double3x3 T = turn(q);
        double3x3 inertia = double3x3(0, 0, 0, 0, 0, 0, 0, 0, 0);
        double3 spin = double3(0, 0, 0);
        for (int i = from; i < to; ++i)
        {
            double* a = g.solid + SOLID * i;
            double3 r = mul(T, place(a));
            double3x3 R = turn(normalize(double4(ld4(s.q, i))));
            double3 was = (double3(ld3(s.x, i)) - o) + (double3(ld3(s.lo, i)) - low) - c;
            spin += a[0] * cross3(was, double3(at3(s.v + 6 * i))) + mul(R, mul(sym(a + 4), mul(transpose(R), double3(at3(s.v + 6 * i + 3)))));
            double3x3 world = mul(mul(T, sym(a + 4)), transpose(T));
            double rr = dot3(r, r);
            inertia += world + a[0] * (double3x3(rr, 0, 0, 0, rr, 0, 0, 0, rr) - outer(r, r));
        }
        double size = 1.0 / max(inertia[0][0] + inertia[1][1] + inertia[2][2], 1.0e-30);
        double3 w = solve(inertia * size, spin * size);
        for (int i = from; i < to; ++i)
        {
            double3 r = mul(T, place(g.solid + SOLID * i));
            for (int k = 0; k < 3; ++k)
            {
                int64_t at = fixed44(float(o[k])) + int64_t((low[k] + c[k] + r[k]) * unit44());
                float hi = float(double(at) / unit44());
                s.x[3 * i + k] = hi;
                s.lo[3 * i + k] = float(double(at - fixed44(hi)) / unit44());
            }
            for (int k = 0; k < 4; ++k) s.q[4 * i + k] = float(q[k]);
            put3(s.v + 6 * i, float3(vc + cross3(w, r)));
            put3(s.v + 6 * i + 3, float3(w));
        }
    }
    float keep = g.calm[0];
    if (keep >= 1.0) return;
    for (int i = from; i < to; ++i)
    {
        float3 v = at3(s.v + 6 * i), w = at3(s.v + 6 * i + 3);
        if (length(v) + float(g.solid[SOLID * i + 16]) * length(w) >= 0.5) continue;
        put3(s.v + 6 * i, v * keep);
        put3(s.v + 6 * i + 3, w * keep);
    }
}
