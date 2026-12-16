// SPDX-License-Identifier: GPL-3.0-or-later
// Warp's 4D Perlin noise and curl noise (warp/native/noise.h, Apache-2.0, NVIDIA) in Slang, same operation
// order. ``precise`` keeps every multiply and add separate, as Warp's CPU build computes them; GPU drivers do
// not round division and square root exactly, so results agree with Warp to a few ULP (tests/simkit measure it).
module noise;
import rand;

float smootherstep(float t) { precise float r = t * t * t * (t * (t * 6.0 - 15.0) + 10.0); return r; }
float smootherstep_gradient(float t) { precise float r = 30.0 * t * t * (t * (t - 2.0) + 1.0); return r; }

float interpolate(float a0, float a1, float t) { precise float r = (a1 - a0) * smootherstep(t) + a0; return r; }

float4 interpolate_gradient_4d(float a0, float a1, float t, float4 d_a0, float4 d_a1, float4 d_t)
{
    precise float4 r = (d_a1 - d_a0) * smootherstep(t) + (a1 - a0) * smootherstep_gradient(t) * d_t + d_a0;
    return r;
}

float4 normalize_w(float4 a)
{
    precise float l2 = a.x * a.x;
    l2 = l2 + a.y * a.y;
    l2 = l2 + a.z * a.z;
    l2 = l2 + a.w * a.w;
    float l = sqrt(l2);
    float4 r = float4(0.0);
    if (l > 0.0) r = float4(a.x / l, a.y / l, a.z / l, a.w / l);
    return r;
}

float4 random_gradient_4d(uint state, int ix, int iy, int iz, int it)
{
    uint idx = (uint(ix) * 73856093u) ^ (uint(iy) * 19349663u) ^ (uint(iz) * 53471161u) ^ (uint(it) * 10000019u + state);
    return normalize_w(sample_unit_hypercube(idx));
}

float dot4(float4 d, float4 g)
{
    precise float r = d.x * g.x;
    r = r + d.y * g.y;
    r = r + d.z * g.z;
    r = r + d.w * g.w;
    return r;
}

float dot_grid_gradient_4d(uint state, int ix, int iy, int iz, int it, float dx, float dy, float dz, float dt)
{
    return dot4(float4(dx, dy, dz, dt), random_gradient_4d(state, ix, iy, iz, it));
}

float noise_4d(uint s, int4 c0, int4 c1, float4 d)
{
    float dx = d.x, dy = d.y, dz = d.z, dt = d.w;
    float xi000 = interpolate(dot_grid_gradient_4d(s, c0.x, c0.y, c0.z, c0.w, dx, dy, dz, dt),
                              dot_grid_gradient_4d(s, c1.x, c0.y, c0.z, c0.w, dx - 1.0, dy, dz, dt), dx);
    float xi100 = interpolate(dot_grid_gradient_4d(s, c0.x, c1.y, c0.z, c0.w, dx, dy - 1.0, dz, dt),
                              dot_grid_gradient_4d(s, c1.x, c1.y, c0.z, c0.w, dx - 1.0, dy - 1.0, dz, dt), dx);
    float yi00 = interpolate(xi000, xi100, dy);
    float xi010 = interpolate(dot_grid_gradient_4d(s, c0.x, c0.y, c1.z, c0.w, dx, dy, dz - 1.0, dt),
                              dot_grid_gradient_4d(s, c1.x, c0.y, c1.z, c0.w, dx - 1.0, dy, dz - 1.0, dt), dx);
    float xi110 = interpolate(dot_grid_gradient_4d(s, c0.x, c1.y, c1.z, c0.w, dx, dy - 1.0, dz - 1.0, dt),
                              dot_grid_gradient_4d(s, c1.x, c1.y, c1.z, c0.w, dx - 1.0, dy - 1.0, dz - 1.0, dt), dx);
    float yi10 = interpolate(xi010, xi110, dy);
    float zi0 = interpolate(yi00, yi10, dz);
    float xi001 = interpolate(dot_grid_gradient_4d(s, c0.x, c0.y, c0.z, c1.w, dx, dy, dz, dt - 1.0),
                              dot_grid_gradient_4d(s, c1.x, c0.y, c0.z, c1.w, dx - 1.0, dy, dz, dt - 1.0), dx);
    float xi101 = interpolate(dot_grid_gradient_4d(s, c0.x, c1.y, c0.z, c1.w, dx, dy - 1.0, dz, dt - 1.0),
                              dot_grid_gradient_4d(s, c1.x, c1.y, c0.z, c1.w, dx - 1.0, dy - 1.0, dz, dt - 1.0), dx);
    float yi01 = interpolate(xi001, xi101, dy);
    float xi011 = interpolate(dot_grid_gradient_4d(s, c0.x, c0.y, c1.z, c1.w, dx, dy, dz - 1.0, dt - 1.0),
                              dot_grid_gradient_4d(s, c1.x, c0.y, c1.z, c1.w, dx - 1.0, dy, dz - 1.0, dt - 1.0), dx);
    float xi111 = interpolate(dot_grid_gradient_4d(s, c0.x, c1.y, c1.z, c1.w, dx, dy - 1.0, dz - 1.0, dt - 1.0),
                              dot_grid_gradient_4d(s, c1.x, c1.y, c1.z, c1.w, dx - 1.0, dy - 1.0, dz - 1.0, dt - 1.0), dx);
    float yi11 = interpolate(xi011, xi111, dy);
    float zi1 = interpolate(yi01, yi11, dz);
    return interpolate(zi0, zi1, dt);
}

// one corner of the 4D gradient: (value, gradient) of dot(d, g)
struct Corner { float v; float4 g; };
Corner corner(uint s, int x, int y, int z, int t, float4 d)
{
    Corner c;
    c.g = random_gradient_4d(s, x, y, z, t);
    c.v = dot4(d, c.g);
    return c;
}

Corner lerp_c(Corner a, Corner b, float t, float4 axis)
{
    Corner r;
    r.v = interpolate(a.v, b.v, t);
    r.g = interpolate_gradient_4d(a.v, b.v, t, a.g, b.g, axis);
    return r;
}

float4 noise_4d_gradient(uint s, int4 c0, int4 c1, float4 d)
{
    float4 X = float4(1, 0, 0, 0), Y = float4(0, 1, 0, 0), Z = float4(0, 0, 1, 0), T = float4(0, 0, 0, 1);
    float dx = d.x, dy = d.y, dz = d.z, dt = d.w;
    float ex = dx - 1.0, ey = dy - 1.0, ez = dz - 1.0, et = dt - 1.0;
    Corner xi000 = lerp_c(corner(s, c0.x, c0.y, c0.z, c0.w, float4(dx, dy, dz, dt)),
                          corner(s, c1.x, c0.y, c0.z, c0.w, float4(ex, dy, dz, dt)), dx, X);
    Corner xi100 = lerp_c(corner(s, c0.x, c1.y, c0.z, c0.w, float4(dx, ey, dz, dt)),
                          corner(s, c1.x, c1.y, c0.z, c0.w, float4(ex, ey, dz, dt)), dx, X);
    Corner xi010 = lerp_c(corner(s, c0.x, c0.y, c1.z, c0.w, float4(dx, dy, ez, dt)),
                          corner(s, c1.x, c0.y, c1.z, c0.w, float4(ex, dy, ez, dt)), dx, X);
    Corner xi110 = lerp_c(corner(s, c0.x, c1.y, c1.z, c0.w, float4(dx, ey, ez, dt)),
                          corner(s, c1.x, c1.y, c1.z, c0.w, float4(ex, ey, ez, dt)), dx, X);
    Corner xi001 = lerp_c(corner(s, c0.x, c0.y, c0.z, c1.w, float4(dx, dy, dz, et)),
                          corner(s, c1.x, c0.y, c0.z, c1.w, float4(ex, dy, dz, et)), dx, X);
    Corner xi101 = lerp_c(corner(s, c0.x, c1.y, c0.z, c1.w, float4(dx, ey, dz, et)),
                          corner(s, c1.x, c1.y, c0.z, c1.w, float4(ex, ey, dz, et)), dx, X);
    Corner xi011 = lerp_c(corner(s, c0.x, c0.y, c1.z, c1.w, float4(dx, dy, ez, et)),
                          corner(s, c1.x, c0.y, c1.z, c1.w, float4(ex, dy, ez, et)), dx, X);
    Corner xi111 = lerp_c(corner(s, c0.x, c1.y, c1.z, c1.w, float4(dx, ey, ez, et)),
                          corner(s, c1.x, c1.y, c1.z, c1.w, float4(ex, ey, ez, et)), dx, X);
    Corner yi00 = lerp_c(xi000, xi100, dy, Y);
    Corner yi10 = lerp_c(xi010, xi110, dy, Y);
    Corner yi01 = lerp_c(xi001, xi101, dy, Y);
    Corner yi11 = lerp_c(xi011, xi111, dy, Y);
    Corner zi0 = lerp_c(yi00, yi10, dz, Z);
    Corner zi1 = lerp_c(yi01, yi11, dz, Z);
    return interpolate_gradient_4d(zi0.v, zi1.v, dt, zi0.g, zi1.g, T);
}

void cell(float4 p, out int4 c0, out float4 d)
{
    float4 f = floor(p);
    precise float4 dd = p - f;
    d = dd;
    c0 = int4(f);
}

public float noise(uint state, float4 xyzt)
{
    int4 c0;
    float4 d;
    cell(xyzt, c0, d);
    return noise_4d(state, c0, c0 + 1, d);
}

public float3 curlnoise(uint state, float4 xyzt, uint octaves, float lacunarity, float gain)
{
    float4 s1 = float4(0.0), s2 = float4(0.0), s3 = float4(0.0);
    float freq = 1.0;
    float amplitude = 1.0;
    for (int i = 0; i < int(octaves); i++)
    {
        precise float4 pt = freq * xyzt;
        int4 c0;
        float4 d;
        cell(pt, c0, d);
        float4 g1 = noise_4d_gradient(state, c0, c0 + 1, d);
        state = rand_init(state, 10019689);
        float4 g2 = noise_4d_gradient(state, c0, c0 + 1, d);
        state = rand_init(state, 13112221);
        float4 g3 = noise_4d_gradient(state, c0, c0 + 1, d);
        precise float4 a1 = s1 + amplitude * g1;
        precise float4 a2 = s2 + amplitude * g2;
        precise float4 a3 = s3 + amplitude * g3;
        s1 = a1; s2 = a2; s3 = a3;
        precise float na = amplitude * gain;
        precise float nf = freq * lacunarity;
        amplitude = na; freq = nf;
    }
    precise float3 r = float3(s3.y - s2.z, s1.z - s3.x, s2.x - s1.y);
    return r;
}
