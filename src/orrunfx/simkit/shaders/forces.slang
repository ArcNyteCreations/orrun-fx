// SPDX-License-Identifier: GPL-3.0-or-later
// The scene's force objects (wind, vortex, magnet) at a point: the Slang twin of coupling/forces.py, which writes the
// buffer read here and explains the model. tests/coupling/test_forces.py holds the two together.
module forces;

static const int HEAD = 8;    // floats before the gust waves: count, time, waves
static const int WAVE = 8;    // floats per wave: wave vector 3, phase, amplitude 3, own rate
static const int WAVES = 8;
static const int REC = 32;    // floats per force (forces.py says which is which)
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

// the air of the forces that act on `who`, less those that also act on `less`; when `only` is not 0, just those that
// act on it too (a simulation inside another's air leaves out what that air carries)
public Air force_air(float* f, float3 p, int who, int less, int only)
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
        if (kind == 2 || (feels & who) == 0 || (feels & less) != 0 || (only != 0 && (feels & only) == 0)) continue;
        float3 d = p - float3(r[4], r[5], r[6]), axis = float3(r[8], r[9], r[10]);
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
                u += abs(speed) * r[16] * gusts(f, (d - axis * (r[12] * t)) * r[17] + r[18], 0.0);
        }
        else
        {
            float x = s / radius, b = 1.0 + x * x;
            float3 e = s > 1.0e-6 * radius ? out / s : float3(0.0);
            float swirl = x > 1.0e-3 ? 1.3980 * (1.0 - exp(-1.2564 * x * x)) / x : 1.7565 * x;
            u = r[12] * swirl * cross(axis, e) - r[13] * (2.0 * x / b) * e + r[14] / (b * b) * axis;
            if (reach > 0.0) edge = fade(s / reach);
            float tall = r[15];
            if (tall > 0.0) edge *= smoothstep(-0.1, 0.0, h / tall) * (1.0 - smoothstep(0.8, 1.0, h / tall));
            if (r[16] > 0.0) u += abs(r[12]) * swirl * r[16] * gusts(f, d * r[17] + r[18], r[19] * t);
        }
        if (edge <= 0.0) continue;
        a.u += edge * u;
        float hold = 1.0 - sq(sq(1.0 - edge));  // full drag through most of the force, none at its edge
        a.w = max(a.w, hold * r[3]);
        a.stir = max(a.stir, edge * r[20]);
    }
    return a;
}

public Air force_air(float* f, float3 p, int who) { return force_air(f, p, who, 0, 0); }

// the wind that moves a still fibre as `a` does with its grip: a thin fibre's drag grows as the 4/3 power of the speed
public float3 fibre_wind(Air a) { return a.w > 0.0 ? a.u * pow(a.w, 0.75) : float3(0.0); }

// acceleration [m/s^2] magnets give iron at p: M grad|B| / density; `mask`: which magnets pull (coupling/forces.py)
public float3 force_pull(float* f, float3 p, int who, int mask)
{
    float3 a = float3(0.0);
    int n = int(f[0]);
    for (int k = 0; k < n; k++)
    {
        float* r = f + HEAD + WAVE * WAVES + REC * k;
        if (int(r[0]) != 2 || (int(r[1]) & who) == 0 || (int(r[29]) & mask) == 0) continue;
        float3 d = p - float3(r[4], r[5], r[6]), axis = float3(r[8], r[9], r[10]);
        float edge = r[7] > 0.0 ? fade(length(d) / r[7]) : 1.0;
        if (edge <= 0.0) continue;
        float3 B = float3(0.0);
        float3 d1 = d - r[25] * axis, d2 = d + r[25] * axis;
        float q1 = dot(d1, d1) + r[26], q2 = dot(d2, d2) + r[26];
        float c1 = r[24] / (q1 * sqrt(q1)), c2 = r[24] / (q2 * sqrt(q2));
        B = c1 * d1 - c2 * d2;
        float size = length(B);
        if (size < 1.0e-12) continue;
        float3 e = B / size;
        float3 grad = (c1 - c2) * e - 3.0 * (c1 / q1 * dot(d1, e) * d1 - c2 / q2 * dot(d2, e) * d2);
        float M = MU * size / (1.0 + MU * size / SATURATION);
        float3 g = r[27] * edge * M / IRON * grad;
        float big = length(g);
        a += big > r[28] ? g * (r[28] / big) : g;
    }
    return a;
}
