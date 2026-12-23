// SPDX-License-Identifier: GPL-3.0-or-later
// See-through portals (orrunrender/portal.py): discs a ray enters to go on from another place. R.g_portal: [0].x the ways
// through, then 5 rows each: 3 of the matrix to the far side, the disc's centre and radius, its front and the matrix's scale.

import res;

int portal_n() { return int(R.g_portal[0].x); }

struct PortalHit
{
    float t;
    int i;  // -1: none
};

// Where a line meets the disc of way i, or -1
float portal_at(int i, float3 o, float3 d)
{
    float4 c = R.g_portal[5 * i + 4];
    float3 n = R.g_portal[5 * i + 5].xyz;
    float dn = dot(d, n);
    if (abs(dn) < 1.0e-9) return -1.0;
    float t = dot(c.xyz - o, n) / dn;
    float3 q = o + d * t - c.xyz;
    return dot(q, q) < c.w * c.w ? t : -1.0;
}

PortalHit portal_trace(float3 o, float3 d, float t_min, float tmax)
{
    PortalHit h;
    h.t = tmax;
    h.i = -1;
    int n = portal_n();
    for (int i = 0; i < n; i++)
    {
        float t = portal_at(i, o, d);
        if (t > t_min && t < h.t)
        {
            h.t = t;
            h.i = i;
        }
    }
    return h;
}

float portal_scale(int i) { return R.g_portal[5 * i + 5].w; }

float3 portal_turn(int i, float3 v)
{
    return float3(dot(R.g_portal[5 * i + 1].xyz, v), dot(R.g_portal[5 * i + 2].xyz, v), dot(R.g_portal[5 * i + 3].xyz, v)) / portal_scale(i);
}

float3 portal_point(int i, float3 x)
{
    float4 p = float4(x, 1.0);
    return float3(dot(R.g_portal[5 * i + 1], p), dot(R.g_portal[5 * i + 2], p), dot(R.g_portal[5 * i + 3], p));
}

// the far side's direction / point as seen from this side
float3 portal_unturn(int i, float3 v)
{
    return (R.g_portal[5 * i + 1].xyz * v.x + R.g_portal[5 * i + 2].xyz * v.y + R.g_portal[5 * i + 3].xyz * v.z) / portal_scale(i);
}

float3 portal_unpoint(int i, float3 x)
{
    float3 v = x - float3(R.g_portal[5 * i + 1].w, R.g_portal[5 * i + 2].w, R.g_portal[5 * i + 3].w);
    return portal_unturn(i, v) / portal_scale(i);
}
