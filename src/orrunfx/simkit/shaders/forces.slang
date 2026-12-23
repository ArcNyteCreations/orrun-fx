// SPDX-License-Identifier: GPL-3.0-or-later
// The scene's force objects (wind, vortex, magnet, push...) at a point: the Slang twin of coupling/forces.py, which writes the
// buffer read here and explains the model. tests/coupling/test_forces.py holds the two together.
module forces;

static const int HEAD = 8;    // floats before the gust waves: count, time, waves, start of the weights, weights a row
static const int WAVE = 8;    // floats per wave: wave vector 3, phase, amplitude 3, own rate
static const int WAVES = 8;
static const int REC = 52;    // floats per force (forces.py says which is which)
static const float MU = 2387324.146;   // 3 / mu0 [A/m per T]: magnetisation of a soft-iron sphere
static const float SATURATION = 1.71e6;  // A/m, iron
static const float IRON = 7870.0;      // kg/m^3

public struct Air
{
    public float3 u;     // the moving air's velocity [m/s], fading to 0 at a force's edges
    public float w;      // how much of the drag towards it to apply (0: out of reach, 1: real drag)
    public float stir;   // rate [1/s] at which it takes water, sand and smoke along bodily
};

float sq(float a) { return a * a; }
float fade(float t) { return t >= 1.0 ? 0.0 : sq(1.0 - t * t); }  // 1 at 0, 0 from 1 on, smooth at both

float3 gusts(float* f, float3 q, float rate)
{
    float3 s = float3(0.0);
    for (int m = 0; m < WAVES; m++)
    {
        float* w = f + HEAD + WAVE * m;
        float c = cos(w[0] * q.x + w[1] * q.y + w[2] * q.z + w[3] + w[7] * rate);
        s += c * float3(w[4], w[5], w[6]);
    }
    return s;
}

bool is_air(int kind) { return kind == 0 || kind == 1 || kind == 4; }

// how strongly a force acts on the object of a row (coupling/forces.py weight_table)
float weight(float* f, float* r, int row) { return f[int(f[3]) + row * int(f[4]) + int(r[29])]; }

// what a force's falloff leaves of it: d from its place, h along its axis, s square to it, dist from what it acts from
float share_of(float* r, float h, float s, float dist)
{
    int zone = int(r[30]);
    float along = zone == 0 ? dist : abs(h), a = 1.0;
    if (r[31] != 0.0 && h * r[31] < 0.0) return 0.0;
    if (r[32] > 0.0) a *= pow(1.0 + max(along - r[33], 0.0), -r[32]);
    if (r[34] > 0.0) a *= 1.0 - smoothstep(0.9, 1.0, along / r[34]);
    if (zone > 0)
    {
        float across = zone == 1 ? s : degrees(s > 0.0 ? atan2(s, abs(h)) : 0.0);
        if (r[37] > 0.0) a *= pow(1.0 + max(across - r[35], 0.0), -r[37]);
        if (r[36] > 0.0) a *= 1.0 - smoothstep(0.9, 1.0, across / r[36]);
    }
    return a;
}

// the air of the forces that act on `who` (an object with weights `row`), less those that also act on `less`; when `only` is not 0, just those that
// act on it too (a simulation inside another's air leaves out what that air carries)
public Air force_air(float* f, float3 p, int who, int row, int less, int only)
{
    Air a;
    a.u = float3(0.0); a.w = 0.0; a.stir = 0.0;
    int n = int(f[0]);
    float t = f[1];
    for (int k = 0; k < n; k++)
    {
        float* r = f + HEAD + WAVE * WAVES + REC * k;
        int kind = int(r[0]);
        int feels = int(r[1]);
        if (!is_air(kind) || (feels & who) == 0 || (feels & less) != 0 || (only != 0 && (feels & only) == 0)) continue;
        float wt = weight(f, r, row);
        if (wt == 0.0) continue;
        float3 d = p - float3(r[4], r[5], r[6]), axis = float3(r[8], r[9], r[10]);
        float3 around = r[44] != 0.0 ? p : d;  // where the gusts are looked up
        float reach = r[7], radius = r[11], h = dot(d, axis);
        float3 out = d - h * axis;
        float s = length(out), edge = 1.0;
        float3 u;
        if (kind == 0)
        {
            int shape = int(r[2]);
            float speed = r[12];
            if (shape == 1)  // beam
            {
                if (h < 0.0) continue;
                float wide = radius + r[21] * h;
                edge = 1.0 - smoothstep(0.75, 1.25, s / wide);
                if (reach > 0.0) edge *= fade(h / reach);
                speed *= radius / wide;
            }
            else if (shape == 2) edge = fade(length(d) / radius);
            u = speed * axis;
            if (r[16] > 0.0)
                u += abs(speed) * r[16] * gusts(f, (around - axis * (r[12] * t)) * r[17] + r[18], r[19] * t);
        }
        else if (kind == 4) u = r[12] * gusts(f, around * r[17] + r[18], r[19] * t);
        else
        {
            float x = s / radius, b = 1.0 + x * x;
            float3 e = s > 1.0e-6 * radius ? out / s : float3(0.0);
            float swirl = x > 1.0e-3 ? 1.3980 * (1.0 - exp(-1.2564 * x * x)) / x : 1.7565 * x;
            u = r[12] * swirl * cross(axis, e) - r[13] * (2.0 * x / b) * e + r[14] / (b * b) * axis;
            if (reach > 0.0) edge = fade(s / reach);
            float tall = r[15];
            if (tall > 0.0) edge *= smoothstep(-0.1, 0.0, h / tall) * (1.0 - smoothstep(0.8, 1.0, h / tall));
            if (r[16] > 0.0) u += abs(r[12]) * swirl * r[16] * gusts(f, around * r[17] + r[18], r[19] * t);
        }
        edge *= share_of(r, h, s, length(d));
        if (edge <= 0.0) continue;
        a.u += edge * wt * u;
        float firm = min(abs(wt), 1.0);
        float hold = firm * (1.0 - sq(sq(1.0 - edge)));  // full drag through most of the force, none at its edge
        a.w = max(a.w, hold * r[3]);
        a.stir = max(a.stir, firm * edge * r[20]);
    }
    return a;
}

public Air force_air(float* f, float3 p, int who, int row) { return force_air(f, p, who, row, 0, 0); }

// the wind that moves a still fibre as `a` does with its grip: a thin fibre's drag grows as the 4/3 power of the speed
public float3 fibre_wind(Air a) { return a.w > 0.0 ? a.u * pow(a.w, 0.75) : float3(0.0); }

// acceleration [m/s^2] a magnet gives iron: M grad|B| / density
float3 magnet(float* r, float3 d, float3 axis)
{
    float edge = r[7] > 0.0 ? fade(length(d) / r[7]) : 1.0;
    if (edge <= 0.0) return float3(0.0);
    float3 d1 = d - r[25] * axis, d2 = d + r[25] * axis;
    float q1 = dot(d1, d1) + r[26], q2 = dot(d2, d2) + r[26];
    float c1 = r[24] / (q1 * sqrt(q1)), c2 = r[24] / (q2 * sqrt(q2));
    float3 B = c1 * d1 - c2 * d2;
    float size = length(B);
    if (size < 1.0e-12) return float3(0.0);
    float3 e = B / size;
    float3 grad = (c1 - c2) * e - 3.0 * (c1 / q1 * dot(d1, e) * d1 - c2 / q2 * dot(d2, e) * d2);
    float M = MU * size / (1.0 + MU * size / SATURATION);
    return r[27] * edge * M / IRON * grad;
}

public struct Act
{
    public float3 a;     // acceleration [m/s^2]
    public float c;      // damping [1/s]
    public float3 spin;  // how fast the path is turned [rad/s]
};

// what the forces that act on mass do at p to what moves at v (coupling/forces.py act_at)
public Act force_act(float* f, float3 p, float3 v, int who, int row)
{
    Act o;
    o.a = float3(0.0); o.c = 0.0; o.spin = float3(0.0);
    int n = int(f[0]);
    float t = f[1];
    for (int k = 0; k < n; k++)
    {
        float* r = f + HEAD + WAVE * WAVES + REC * k;
        int kind = int(r[0]);
        if (is_air(kind) || (int(r[1]) & who) == 0) continue;
        float wt = weight(f, r, row);
        if (wt == 0.0) continue;
        float3 d = p - float3(r[4], r[5], r[6]), axis = float3(r[8], r[9], r[10]);
        float h = dot(d, axis);
        float3 out = d - h * axis;
        int from = int(r[45]);
        float3 src = from == 1 ? out : from == 2 ? h * axis : d;
        float far = length(src), share = wt * share_of(r, h, length(out), far);
        if (share == 0.0) continue;
        float3 a = float3(0.0);
        if (kind == 2) a = magnet(r, d, axis);
        else if (kind == 3)
        {
            a = r[38] * (from == 3 ? axis : src / max(far, r[11]));
            if (r[16] > 0.0) a += abs(r[38]) * r[16] * gusts(f, (r[44] != 0.0 ? p : d) * r[17] + r[18], r[19] * t);
        }
        else if (kind == 6) a = -r[39] * (1.0 - r[40] / max(far, max(r[40], 1.0e-6) * 1.0e-3)) * src;
        else if (kind == 7) o.spin += share * r[43] * axis;
        float big = length(a);
        o.a += share * (big > r[28] ? a * (r[28] / big) : a);
        o.c += max(share, 0.0) * (r[41] + r[42] * length(v));
    }
    return o;
}

// v after dt seconds of it: damping is taken at the end of the step, and a bent path keeps its speed
public float3 force_kick(Act o, float3 v, float dt)
{
    float3 u = (v + dt * o.a) / (1.0 + dt * o.c), w = dt * o.spin;
    float a = length(w);
    if (a < 1.0e-9) return u;
    float3 k = w / a;
    return u * cos(a) + cross(k, u) * sin(a) + k * dot(k, u) * (1.0 - cos(a));
}
