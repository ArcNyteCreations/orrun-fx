// Twist, then bend, a shape's own space. warp: rest to bent. unwarp: bent to rest, with its slope (rows) and the most it stretches a step.
struct Warp { float4 o; float4 u; float4 v; float4 k; };   // o.w length L along u, u.w bend angle, v.w twist angle, k spare
static float3 cw(Warp w) { return cross(w.u.xyz, w.v.xyz); }
float3 warp(Warp w, float3 q)
{
    float3 r = q - w.o.xyz, l = float3(dot(r, w.u.xyz), dot(r, w.v.xyz), dot(r, cw(w))); float L = w.o.w, A = w.u.w, c = clamp(l.x, 0.0, L), a = w.v.w * c / L, C = cos(a), S = sin(a);
    l.yz = float2(C * l.y - S * l.z, S * l.y + C * l.z);
    if (abs(A) > 1.0e-6) { float R = L / A, f = c / R; float3 m = l; float e = l.x - c; m.x = (R - l.y) * sin(f) + e * cos(f); m.y = R - (R - l.y) * cos(f) + e * sin(f); l = m; }
    return w.o.xyz + l.x * w.u.xyz + l.y * w.v.xyz + l.z * cw(w);
}
float3 unwarp(Warp w, float3 x, out float3x3 J, out float most)
{
    float3 r = x - w.o.xyz, U = w.u.xyz, V = w.v.xyz, W = cw(w), l = float3(dot(r, U), dot(r, V), dot(r, W)); float L = w.o.w, A = w.u.w; float3 ds = float3(1, 0, 0), dy = float3(0, 1, 0); float s = l.x, y = l.y; most = 1.0;
    if (abs(A) > 1.0e-6)
    {
        float R = L / A, sg = sign(A), f = atan2(sg * l.x, sg * (R - l.y)), c = clamp(f * R, 0.0, L), g = c / R, C = cos(g), S = sin(g);
        if (f * R > 0.0 && f * R < L) { float d = length(float2(l.x, R - l.y)); s = c; y = R - sg * d; ds = float3(C, S, 0) * (abs(R) / d); dy = float3(-S, C, 0); most = max(1.0, abs(R) / d); }
        else { float2 h = float2(l.x - R * S, l.y - R + R * C); s = c + h.x * C + h.y * S; y = -h.x * S + h.y * C; ds = float3(C, S, 0); dy = float3(-S, C, 0); }
    }
    float T = w.v.w / L, a = T * clamp(s, 0.0, L), C = cos(a), S = sin(a), z = l.z; bool in = s > 0.0 && s < L; float2 yz = float2(C * y + S * z, -S * y + C * z);
    float3 dz = float3(0, 0, 1), k = in ? ds * T : float3(0); float3 a1 = C * dy + S * dz + k * yz.y, a2 = -S * dy + C * dz - k * yz.x; if (in) most *= 1.0 + abs(T) * length(yz);
    // back to the shape's axes: q = o + s U + yz.x V + yz.y W, and slopes are taken along x's own axes
    float3 g0 = ds.x * U + ds.y * V + ds.z * W, g1 = a1.x * U + a1.y * V + a1.z * W, g2 = a2.x * U + a2.y * V + a2.z * W;
    J = float3x3(U.x * g0 + V.x * g1 + W.x * g2, U.y * g0 + V.y * g1 + W.y * g2, U.z * g0 + V.z * g1 + W.z * g2);
    return w.o.xyz + s * U + yz.x * V + yz.y * W;
}
