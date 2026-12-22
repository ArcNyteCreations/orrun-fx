// SPDX-License-Identifier: GPL-3.0-or-later
// Moist air on the sparse gas grid (weather/vk.py, docs/WEATHER.md): clouds, rain and snow. Reimplemented from the
// papers named in docs/WEATHER.md. Grid access, reductions and the pressure solve are gas.slang's.
//
// The fields hold differences from a still, layered sky: velocity from the wind profile, theta (potential
// temperature) and the vapour and cloud water mixing ratios from the sounding, so a tile that sleeps (all zeros)
// is undisturbed air. The sky's profile is a table of BASEF floats per level k (one row under the floor, one over
// the lid): the air's density falls with height and the flow keeps div(rho0 u) = 0 (anelastic, Lipps and Hemler 1982).
#include "gas.slang"

static const int BASEF = 16;
static const int B_RHO = 0, B_TH = 1, B_PI = 2, B_P = 3, B_QV = 4, B_QC = 5, B_U = 6, B_V = 7, B_RHOF = 8, B_SRHO = 9,
                 B_DAMP = 10, B_LIFT = 11;
static const float GRAV = 9.81, CP = 1004.0, RD = 287.04, RV = 461.5, LV = 2.501e6, LS = 2.834e6;
static const float EPS = RD / RV;

struct Ground  // the land under the weather: a height per grid column (w x h columns from column (i0, j0))
{
    float* height;   // metres above the domain's floor; 0 = the floor itself
    float* fall;     // 2 per column: rain and snow landed so far [kg/m^2 = mm]
    int i0, j0, w, h;
    int nz, has;     // levels of the base table; 1 = height holds land
};

float base(float* b, int nz, int k, int col) { return b[clamp(k + 1, 0, nz + 1) * BASEF + col]; }

float base_at(Grid* g, float* b, int nz, float z, int col)  // between level centres, z in world metres
{
    float q = (z - g.oz) * g.inv_dx - 0.5;
    int k = int(floor(q));
    float t = q - float(k);
    return base(b, nz, k, col) * (1.0 - t) + base(b, nz, k + 1, col) * t;
}

int column(Ground* l, int i, int j)
{
    int a = i - l.i0, b = j - l.j0;
    if (a < 0 || b < 0 || a >= l.w || b >= l.h) return -1;
    return b * l.w + a;
}

float land_height(Ground* l, int i, int j)
{
    if (l.has == 0) return 0.0;
    int a = clamp(i - l.i0, 0, l.w - 1), b = clamp(j - l.j0, 0, l.h - 1);
    return l.height[b * l.w + a];
}

bool is_land(Grid* g, Ground* l, int i, int j, int k)
{
    return l.has != 0 && (float(k) + 0.5) * g.dx < land_height(l, i, j);
}

// ---------------------------------------------------------------------------------------------------------------
// advection. s1 = nz as float in every kernel that reads the base table (p[15] = table)
float3 air(Grid* g, float* u, float* v, float* w, float* b, int nz, float3 p)
{
    return float3(sample(g, u, p, FACE_X) + base_at(g, b, nz, p.z, B_U), sample(g, v, p, FACE_Y) + base_at(g, b, nz, p.z, B_V),
                  sample(g, w, p, FACE_Z));
}

float3 trace_back(Grid* g, float* u, float* v, float* w, float* b, int nz, float3 p, float dt)
{
    float3 mid = p - 0.5 * dt * air(g, u, v, w, b, nz, p);
    return p - dt * air(g, u, v, w, b, nz, mid);
}

// the wind profile a carried velocity brings along: its own level's minus the one it lands on
float wind_shift(Grid* g, float* b, int nz, int axis, float z_from, float z_to)
{
    if (axis > 1) return 0.0;
    int col = axis == 0 ? B_U : B_V;
    return base_at(g, b, nz, z_from, col) - base_at(g, b, nz, z_to, col);
}

ENTRY void wx_advect(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w, p3 src, p4 dst, p15 base; s0 dt; i0 axis, i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int axis = A.i[0], nz = A.i[1];
    float3 p = face_centre(g, axis, i, j, k);
    float3 q = trace_back(g, A.p[0], A.p[1], A.p[2], A.p[15], nz, p, A.s[0]);
    A.p[4][n] = sample(g, A.p[3], q, offset_of(axis)) + wind_shift(g, A.p[15], nz, axis, q.z, p.z);
}

ENTRY void wx_maccormack(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0..2 u v w, p3 orig, p4 fwd, p5 back, p6 dst, p15 base; s0 dt; i0 axis, i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int axis = A.i[0], nz = A.i[1];
    float3 p = face_centre(g, axis, i, j, k);
    float3 q = trace_back(g, A.p[0], A.p[1], A.p[2], A.p[15], nz, p, A.s[0]);
    float sh = wind_shift(g, A.p[15], nz, axis, q.z, p.z);
    float2 r = sample_range(g, A.p[3], q, offset_of(axis)) + sh;
    float fwd = A.p[4][n];
    float x = fwd + 0.5 * (A.p[3][n] - A.p[5][n]);
    if (x < r.x || x > r.y) x = fwd;
    A.p[6][n] = x;
}

float wx_speed(Grid* g, float* f, float* b, int nz, int axis, int i, int j, int k)
{
    if (axis == 2) return face_speed(g, f, 2, i, j, k);
    if (beyond(g, i, j, k) || beyond(g, i - step_of(axis, 0), j - step_of(axis, 1), k)) return 0.0;
    return face_speed(g, f, axis, i, j, k) + base(b, nz, k, axis == 0 ? B_U : B_V);
}

// slope for the flux below: third order in space and time where the field is smooth (Leonard 1991's QUICKEST),
// limited so no new extremes appear. a, b: the differences behind and ahead, c the Courant number (0..1)
float sharp_slope(float a, float b, float c)
{
    if (a * b <= 0.0) return 0.0;
    float s = min(((1.0 + c) * abs(a) + (2.0 - c) * abs(b)) / 3.0, 2.0 * min(abs(a), abs(b)));
    return b < 0.0 ? -s : s;
}

// flux through a cell's low face, in cells' worth of the carried value
float carried(Grid* g, float* f, float c, int axis, int i, int j, int k)
{
    if (c == 0.0) return 0.0;
    int di = step_of(axis, 0), dj = step_of(axis, 1), dk = step_of(axis, 2);
    float fu, fuu, fd;
    if (c > 0.0)
    {
        fu = value_n(g, f, i - di, j - dj, k - dk);
        fuu = value_n(g, f, i - 2 * di, j - 2 * dj, k - 2 * dk);
        fd = value_n(g, f, i, j, k);
    }
    else
    {
        fd = value_n(g, f, i - di, j - dj, k - dk);
        fu = value_n(g, f, i, j, k);
        fuu = value_n(g, f, i + di, j + dj, k + dk);
    }
    return c * (fu + 0.5 * (1.0 - abs(c)) * sharp_slope(fu - fuu, fd - fu, min(abs(c), 1.0)));
}

// how fast what falls falls [m/s]: rain or snow by temperature. Where the updraught packs much frozen water into the air
// it rimes into soft hail, which falls like rain does: its share by temperature is Khairoutdinov and Randall 2003's
float falling(float T, float rq, float share, float v_rain, float v_snow)
{
    float rimed = clamp((T - 223.16) / 60.0, 0.0, 1.0) * smoothstep(0.5e-3, 2.0e-3, rq);
    return v_rain * share + lerp(v_snow, v_rain, rimed) * (1.0 - share);
}

ENTRY void wx_carry(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // One finite-volume step of theta', qv', qc' or the falling water. p0..2 u v w, p3 src, p4 dst, p5 theta' (for
    // the share that falls as rain), p6 the land (Ground), p15 base; s0 dt, s1 / s2 rain / snow fall speed [m/s],
    // s3 T_snow, s4 T_rain; i0 base column of the field (-1: none, the falling water), i1 nz, i2 1 = record what lands
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* u = A.p[0]; float* v = A.p[1]; float* w = A.p[2]; float* f = A.p[3]; float* b = A.p[15];
    Ground* l = (Ground*)A.p[6];
    int col = A.i[0], nz = A.i[1];
    if (is_land(g, l, i, j, k)) { A.p[4][n] = 0.0; return; }
    float r = A.s[0] * g.inv_dx;
    float x = f[n];
    x += carried(g, f, wx_speed(g, u, b, nz, 0, i, j, k) * r, 0, i, j, k)
       - carried(g, f, wx_speed(g, u, b, nz, 0, i + 1, j, k) * r, 0, i + 1, j, k);
    x += carried(g, f, wx_speed(g, v, b, nz, 1, i, j, k) * r, 1, i, j, k)
       - carried(g, f, wx_speed(g, v, b, nz, 1, i, j + 1, k) * r, 1, i, j + 1, k);
    float rho = base(b, nz, k, B_RHO);
    float lo = base(b, nz, k, B_RHOF) / rho, hi = base(b, nz, k + 1, B_RHOF) / rho;
    float cl = wx_speed(g, w, b, nz, 2, i, j, k) * r, ch = wx_speed(g, w, b, nz, 2, i, j, k + 1) * r;
    if (col >= 0)
    {
        // plus the sky's own profile carried up and down past this level
        float q0 = base(b, nz, k, col);
        float ql = 0.5 * (q0 + base(b, nz, k - 1, col)), qh = 0.5 * (q0 + base(b, nz, k + 1, col));
        x += lo * (carried(g, f, cl, 2, i, j, k) + cl * (ql - q0)) - hi * (carried(g, f, ch, 2, i, j, k + 1) + ch * (qh - q0));
        if (col == B_QV || col == B_QC) x = max(x, -q0);
        A.p[4][n] = x;
        return;
    }
    // falling water: each face carries the water of the cell above it at its fall speed on top of the air's own
    float* th = A.p[5];
    float share[2], fall[2];
    for (int e = 0; e < 2; e++)
    {
        int kk = k + e;
        float T = (base(b, nz, kk, B_TH) + value_n(g, th, i, j, kk)) * base(b, nz, kk, B_PI);
        share[e] = clamp((T - A.s[3]) / (A.s[4] - A.s[3]), 0.0, 1.0);
        fall[e] = falling(T, base(b, nz, kk, B_RHO) * value_n(g, f, i, j, kk), share[e], A.s[1], A.s[2]) * r;
    }
    float vl = fall[0], vh = fall[1];
    bool ground = beyond(g, i, j, k - 1) || is_land(g, l, i, j, k - 1);
    float inflow = beyond(g, i, j, k + 1) ? 0.0 : hi * carried(g, f, ch - vh, 2, i, j, k + 1);
    float outflow;
    if (ground)
    {
        outflow = -lo * vl * f[n];
        int c2 = column(l, i, j);
        if (A.i[2] != 0 && c2 >= 0)
        {
            float mm = -outflow * rho * g.dx;
            l.fall[2 * c2] += mm * share[0];
            l.fall[2 * c2 + 1] += mm * (1.0 - share[0]);
        }
    }
    else outflow = lo * carried(g, f, cl - vl, 2, i, j, k);
    A.p[4][n] = max(x + outflow - inflow, 0.0);
}

ENTRY void wx_diffuse(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // subgrid mixing of a carried difference (gas_diffuse_var with the air's density at the faces, so it keeps
    // water): p0 f, p1 nu_t, p2 out, p6 land, p15 base; s0 dt / dx^2, s1 1 / Prandtl; i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* f = A.p[0]; float* nu = A.p[1]; float* b = A.p[15];
    Ground* l = (Ground*)A.p[6];
    int nz = A.i[1];
    float f0 = f[n];
    A.p[2][n] = f0;
    if (is_land(g, l, i, j, k)) return;
    float acc = 0.0;
    for (int q = 0; q < 6; q++)
    {
        int3 o = int3(0);
        o[q >> 1] = (q & 1) == 0 ? -1 : 1;
        int m = index_n(g, i + o.x, j + o.y, k + o.z);
        if (m < 0 || is_land(g, l, i + o.x, j + o.y, k + o.z)) continue;
        float rf = q == 4 ? base(b, nz, k, B_RHOF) : (q == 5 ? base(b, nz, k + 1, B_RHOF) : base(b, nz, k, B_RHO));
        acc += rf * 0.5 * (nu[n] + nu[m]) * (f[m] - f0);
    }
    A.p[2][n] = f0 + A.s[0] * A.s[1] * acc / base(b, nz, k, B_RHO);
}

// ---------------------------------------------------------------------------------------------------------------
// water: vapour, cloud and what falls (weather/sounding.py holds the numpy twins)
float share_liquid(float T) { return clamp((T - 253.16) / 20.0, 0.0, 1.0); }

float q_sat(float T, float p)
{
    float a = share_liquid(T);
    float ew = min(611.2 * exp(17.67 * (T - 273.15) / (T - 29.65)), 0.5 * p);
    float ei = min(610.78 * exp(21.875 * (T - 273.16) / (T - 7.66)), 0.5 * p);
    return EPS * (a * ew / (p - ew) + (1.0 - a) * ei / (p - ei));
}

ENTRY void wx_micro(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 theta', p1 qv', p2 qc', p3 falling water, p6 land, p15 base; s0 dt, s1 autoconversion [1/s], s2 its
    // threshold [kg/kg], s3 collection, s4 evaporation strength; i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* b = A.p[15];
    int nz = A.i[1];
    if (is_land(g, (Ground*)A.p[6], i, j, k)) return;
    float th0 = base(b, nz, k, B_TH), pi = base(b, nz, k, B_PI), p = base(b, nz, k, B_P), rho = base(b, nz, k, B_RHO);
    float qv0 = base(b, nz, k, B_QV), qc0 = base(b, nz, k, B_QC);
    float dt = A.s[0];
    float T = (th0 + A.p[0][n]) * pi;
    float qv = qv0 + A.p[1][n], qc = qc0 + A.p[2][n], qp = A.p[3][n];
    float dT = 0.0, dv = 0.0, dc = 0.0;
    // Kessler: cloud droplets merge into drops past a threshold, falling drops sweep up more (exact per step: never
    // more than there is)
    if (qc > 0.0 && A.s[1] > 0.0)
    {
        float made = A.s[1] * max(qc - A.s[2], 0.0) + A.s[3] * qc * pow(max(qp, 0.0), 0.875);
        float m = qc * (1.0 - exp(-made * dt / qc));
        dc -= m;
        qp += m;
    }
    float a = share_liquid(T), L = a * LV + (1.0 - a) * LS;
    float qs = q_sat(T, p);
    // drops falling through dry air evaporate and cool it (Klemp and Wilhelmson 1978's ventilated rate)
    if (qp > 0.0 && qv < qs && A.s[4] > 0.0)
    {
        float rq = rho * qp;
        float rate = A.s[4] * (1.0 - qv / qs) * (1.6 + 30.39 * pow(rq, 0.2046)) * pow(rq, 0.525)
                     / ((2.03e4 + 9.584e6 / (p * qs)) * rho);
        float dqs = qs * L / (RV * T * T);
        float m = min(min(rate * dt, qp), (qs - qv) / (1.0 + L / CP * dqs));
        qp -= m;
        dv += m;
        dT -= L / CP * m;
    }
    // saturation adjustment: Newton steps on the one unknown, the water that changes phase
    float T1 = T + dT, v1 = qv + dv, c1 = max(qc + dc, 0.0);
    float x = 0.0;
    for (int it = 0; it < 4; it++)
    {
        float t = T1 + L / CP * x;
        float s = q_sat(t, p);
        float slope = (q_sat(t + 0.05, p) - q_sat(t - 0.05, p)) * 10.0;
        x = clamp(x + (v1 - x - s) / (1.0 + slope * L / CP), -c1, v1);
    }
    A.p[0][n] += (dT + L / CP * x) / pi;
    A.p[1][n] += dv - x;
    A.p[2][n] += dc + x;
    A.p[3][n] = qp;
}

// ---------------------------------------------------------------------------------------------------------------
// forces
ENTRY void wx_buoyancy(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 theta', p1 qv', p2 qc', p3 falling water, p4 w, p15 base; s0 dt; i1 nz. Warm and moist air rises, the
    // weight of the water it carries pulls down.
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* b = A.p[15];
    int nz = A.i[1];
    float acc = 0.0;
    for (int e = 0; e < 2; e++)
    {
        int m = index_n(g, i, j, k - e);
        if (m < 0) continue;
        acc += 0.5 * GRAV * (A.p[0][m] / base(b, nz, k - e, B_TH) + (1.0 / EPS - 1.0) * A.p[1][m] - A.p[2][m] - A.p[3][m]);
    }
    A.p[4][n] += A.s[0] * acc;
}

ENTRY void wx_forcing(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // the sun-warmed, wet ground feeds the lowest air; slow large-scale lift; a sponge under the lid.
    // p0 theta', p1 qv', p2 w, p6 land, p15 base; s0 dt, s1 heat [W/m^2], s2 evaporation [W/m^2], s3 patch size [m],
    // s4 patchiness 0..1, s5 time, s6..9 region x0 y0 x1 y1, s10 its soft edge [m]; i1 nz, i2 seed, i3 lift on
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* b = A.p[15];
    int nz = A.i[1];
    Ground* l = (Ground*)A.p[6];
    if (is_land(g, l, i, j, k)) return;
    float3 p = cell_centre(g, i, j, k);
    float dt = A.s[0];
    float edge = min(min(p.x - A.s[6], A.s[8] - p.x), min(p.y - A.s[7], A.s[9] - p.y));
    float inside = smoothstep(0.0, 1.0, clamp(edge / max(A.s[10], g.dx), 0.0, 1.0));
    float rho = base(b, nz, k, B_RHO), pi = base(b, nz, k, B_PI);
    if (inside > 0.0 && (beyond(g, i, j, k - 1) || is_land(g, l, i, j, k - 1)))
    {
        float f = 1.0 / max(A.s[3], g.dx);
        uint st = rand_init(A.i[2]);
        float nz1 = noise(st, float4(p.x * f, p.y * f, 0.37, A.s[5] / 1200.0));
        float nz2 = noise(st, float4(p.x * f * 2.17, p.y * f * 2.17, 5.7, A.s[5] / 600.0));
        float patch = max(1.0 + A.s[4] * 3.0 * (nz1 + 0.5 * nz2), 0.0) * inside;
        A.p[0][n] += dt * A.s[1] * patch / (rho * CP * pi * g.dx);
        A.p[1][n] += dt * A.s[2] * patch / (rho * LV * g.dx);
    }
    float lift = base(b, nz, k, B_LIFT) * inside;
    if (A.i[3] != 0 && lift != 0.0)
    {
        float f = 1.0 / max(A.s[3], g.dx);
        float v = 1.0 + A.s[4] * 1.5 * noise(rand_init(A.i[2] + 7), float4(p.x * f, p.y * f, p.z * f, A.s[5] / 1800.0));
        float z = dt * lift * v / (2.0 * g.dx);
        A.p[0][n] -= z * (base(b, nz, k + 1, B_TH) - base(b, nz, k - 1, B_TH));
        A.p[1][n] = max(A.p[1][n] - z * (base(b, nz, k + 1, B_QV) - base(b, nz, k - 1, B_QV)), -base(b, nz, k, B_QV));
    }
    float damp = base(b, nz, k, B_DAMP);
    if (damp > 0.0)
    {
        float s = exp(-damp * dt);
        A.p[0][n] *= s;
        A.p[2][n] *= s;
    }
}

ENTRY void wx_bubble(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // a warm (and moister) lump of air to start a cloud, cos^2 shaped (Bryan and Fritsch 2002): p0 theta', p1 qv',
    // p15 base; s0..2 centre, s3..5 radii, s6 kelvin, s7 relative humidity to fill to (0: leave); i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    float* b = A.p[15];
    int nz = A.i[1];
    float3 q = (cell_centre(g, i, j, k) - float3(A.s[0], A.s[1], A.s[2])) / float3(A.s[3], A.s[4], A.s[5]);
    float r = length(q);
    if (r >= 1.0) return;
    float bump = cos(0.5 * 3.14159265 * r);
    bump = bump * bump;
    A.p[0][n] += A.s[6] * bump;
    if (A.s[7] > 0.0)
    {
        float T = (base(b, nz, k, B_TH) + A.p[0][n]) * base(b, nz, k, B_PI);
        float want = A.s[7] * q_sat(T, base(b, nz, k, B_P)) - base(b, nz, k, B_QV);
        A.p[1][n] = max(A.p[1][n], bump * want);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// projection to div(rho0 u) = 0. The unknown is sqrt(rho0) phi: its matrix has -1 off the diagonal, as the gas's, and
// the density only on the diagonal (rho0 at a face is the geometric mean of the cells')
ENTRY void wx_land(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // the land as solids where the air stands still: p0 solid, p1 su, p2 sv, p6 land, p15 base; i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    Ground* l = (Ground*)A.p[6];
    int nz = A.i[1];
    if (is_land(g, l, i, j, k)) A.p[0][n] = 1.0;
    A.p[1][n] = -base(A.p[15], nz, k, B_U);  // (stored velocities are differences from the wind profile)
    A.p[2][n] = -base(A.p[15], nz, k, B_V);
}

ENTRY void wx_divergence(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1..3 u v w, p4 rhs, p15 base; i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    if (((int*)A.p[0])[n] != 1) { A.p[4][n] = 0.0; return; }
    float* u = A.p[1]; float* v = A.p[2]; float* w = A.p[3]; float* b = A.p[15];
    int nz = A.i[1];
    float rho = base(b, nz, k, B_RHO);
    float d = (upper_face(g, u, n, i + 1, j, k) - u[n] + upper_face(g, v, n, i, j + 1, k) - v[n]
             + (base(b, nz, k + 1, B_RHOF) * upper_face(g, w, n, i, j, k + 1) - base(b, nz, k, B_RHOF) * w[n]) / rho)
              * g.inv_dx;
    A.p[4][n] = -d * g.dx * g.dx * base(b, nz, k, B_SRHO);
}

ENTRY void wx_subtract_gradient(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 pressure, p2..4 u v w, p15 base; i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    VOXEL(g)
    int* kind = (int*)A.p[0]; float* p = A.p[1]; float* b = A.p[15];
    int nz = A.i[1];
    float inv = g.inv_dx / base(b, nz, k, B_SRHO);
    float pc0 = kind[n] != 1 ? 0.0 : p[n];
    if (!face_solid(g, kind, 0, i, j, k)) A.p[2][n] -= (pc0 - pressure_at(g, kind, p, i - 1, j, k)) * inv;
    if (!face_solid(g, kind, 1, i, j, k)) A.p[3][n] -= (pc0 - pressure_at(g, kind, p, i, j - 1, k)) * inv;
    if (!face_solid(g, kind, 2, i, j, k))
        A.p[4][n] -= pc0 * inv - pressure_at(g, kind, p, i, j, k - 1) * g.inv_dx / base(b, nz, k - 1, B_SRHO);
}

float wx_row(Grid* g, int* kind, float* x, float* b, int n, int i, int j, int k)
{
    float diag;
    float s = neighbours(g, kind, x, i, j, k, diag);
    int nz = int(b[15]);  // the table's first row carries its own length
    float r0 = base(b, nz, k, B_SRHO);
    if (kind_at(g, kind, i, j, k - 1) != 2) diag += base(b, nz, k - 1, B_SRHO) / r0 - 1.0;
    if (kind_at(g, kind, i, j, k + 1) != 2) diag += base(b, nz, k + 1, B_SRHO) / r0 - 1.0;
    return diag * x[n] - s;
}

ENTRY void wx_apply(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 x, p2 out, p4 base (VkPressure.operator)
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int* kind = (int*)A.p[0];
    A.p[2][n] = kind[n] != 1 ? 0.0 : wx_row(g, kind, A.p[1], A.p[4], n, i, j, k);
}

ENTRY void wx_residual(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // p0 kind, p1 x, p2 b, p3 r, p4 base
    Args* A = pc.a; Grid* g = pc.g;
    GUARD
    VOXEL(g)
    int* kind = (int*)A.p[0];
    A.p[3][n] = kind[n] != 1 ? 0.0 : A.p[2][n] - wx_row(g, kind, A.p[1], A.p[4], n, i, j, k);
}

[shader("compute")][numthreads(64, 1, 1)]
void wx_tile_courant(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    // per active tile: the largest total Courant speed (|u| + |v| + |w| at a voxel's faces, wind and fall included) and
    // the largest single speed. p0..2 u v w, p3 falling water, p4 out (2 per tile), p15 base; s0 / s1 fall speeds; i1 nz
    Args* A = pc.a; Grid* g = pc.g;
    uint t = group_flat(gid);
    if (t >= uint(g.n_active)) return;
    int slot = g.active[t];
    int3 tc = int3(g.slot_coord[3 * slot], g.slot_coord[3 * slot + 1], g.slot_coord[3 * slot + 2]);
    set_home(g, slot, tc);
    float* b = A.p[15];
    int nz = A.i[1];
    float acc = 0.0;
    for (int e = 0; e < 8; e++)
    {
        int q = int(lt.x) * 8 + e;
        int i = tc.x * 8 + (q >> 6), j = tc.y * 8 + ((q >> 3) & 7), k = tc.z * 8 + (q & 7);
        float fall = A.p[3][slot * 512 + q] > 0.0 ? max(A.s[0], A.s[1]) : 0.0;
        float sx = max(abs(wx_speed(g, A.p[0], b, nz, 0, i, j, k)), abs(wx_speed(g, A.p[0], b, nz, 0, i + 1, j, k)));
        float sy = max(abs(wx_speed(g, A.p[1], b, nz, 1, i, j, k)), abs(wx_speed(g, A.p[1], b, nz, 1, i, j + 1, k)));
        float sz = max(abs(wx_speed(g, A.p[2], b, nz, 2, i, j, k)), abs(wx_speed(g, A.p[2], b, nz, 2, i, j, k + 1)));
        acc = max(acc, sx + sy + sz + fall);
    }
    float r = tree(lt.x, acc, 1);
    if (lt.x == 0) A.p[4][t] = r;
}
