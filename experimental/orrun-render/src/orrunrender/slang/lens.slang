// SPDX-License-Identifier: GPL-3.0-or-later
// The film camera beyond a pinhole or a thin round lens (orrunrender/lens.py CameraFilm): projections, shift, distortion,
// aperture shape, tilted focus, fringing, dark corners, clipping, the pixel filter, the shutter's opening and rolling
// shutter, spherical 3D and cameras written by the user. The film kernel and the first-hit passes make their rays here.
// With CAM_X false nothing of it is compiled in, and they keep their own plain ray.
//
// Conventions: camera space is x right, y up, z forward. "ndc" is the frame, x in [-1, 1] across its width and y scaled
// by the same length, so a circle in ndc is a circle on the picture.

import res;
import sampler;

extern static const bool CAM_X = false;

static const float LENS_PI = 3.14159265358979;
static const int LENS_ROWS = 20;  // lens.py ROWS: rows of R.g_cam before the tables

struct CamIn
{
    float2 ndc;     // where on the frame, before shift and distortion
    float2 uv;      // the same in [0, 1]^2, (0, 0) at the bottom left
    float2 lens;    // two random numbers for the point on the lens
    float time;     // the moment in the shutter, [0, 1]
    float tan_half; // tan(horizontal field of view / 2)
    float lens_r;   // lens radius (scene units), 0 = everything sharp
    float focus;    // focus distance along the view axis
    float hue;      // -1 blue .. 0 green .. 1 red, for fringing
};

struct CamRay
{
    float3 o;       // camera space, scene units
    float3 d;       // unit, camera space
    float w;        // how much of the light arrives; 0 = this point of the picture is black
};

// A camera written by the user (CameraFilm.code): a struct with this function
interface ICamera
{
    static CamRay ray(CamIn c);
};

struct NoCamera : ICamera
{
    static CamRay ray(CamIn c)
    {
        CamRay r;
        r.o = float3(0.0);
        r.d = normalize(float3(c.ndc * c.tan_half, 1.0));
        r.w = 1.0;
        return r;
    }
};

extern struct CustomCamera : ICamera = NoCamera;

float4 cam_row(int i) { return R.g_cam[i]; }

// one number of a table that starts at row ``at``
float cam_num(int at, int i) { return R.g_cam[at + i / 4][i & 3]; }

// a table of n values at even steps of u, read linearly
float cam_table(int at, int n, float u)
{
    float x = clamp(u, 0.0, 1.0) * float(n - 1);
    int i = min(int(x), n - 2);
    return lerp(cam_num(at, i), cam_num(at, i + 1), x - float(i));
}

// where in the pixel a sample falls: 0.5 +- the filter's reach
float2 cam_jitter(float2 u)
{
    int4 t = int4(cam_row(15));
    if (t.y == 0) return u;
    return 0.5 + float2(cam_table(t.x, t.y, u.x), cam_table(t.x, t.y, u.y));
}

// the moment in the shutter of a sample on picture position uv: the opening curve, then the rolling shutter (a line that
// scans the frame while each part of it stays open for ``share`` of the time)
float cam_time(float u, float2 uv)
{
    int4 t = int4(cam_row(15));
    if (t.w != 0) u = cam_table(t.z, t.w, u);
    float4 rs = cam_row(14);
    if (rs.x > 0.0)
    {
        int dir = int(rs.x);  // 1 top to bottom, 2 bottom to top, 3 left to right, 4 right to left
        float at = dir == 1 ? 1.0 - uv.y : (dir == 2 ? uv.y : (dir == 3 ? uv.x : 1.0 - uv.x));
        u = at * (1.0 - rs.y) + u * rs.y;
    }
    return clamp(u, 0.0, 0.999999);
}

// frame position -> (ndc, uv) of pixel (px, py) of the rendered region, jittered
void cam_place(int px, int py, float2 jit, out float2 ndc, out float2 uv)
{
    float4 fr = cam_row(2);  // the region's corner in the full frame; the full frame's size
    uv = float2((float(px) + fr.x + jit.x) / fr.z, 1.0 - (float(py) + fr.y + jit.y) / fr.w);
    ndc = float2(uv.x * 2.0 - 1.0, (uv.y * 2.0 - 1.0) * cam_row(1).w);
}

// what the picture shows at p is what an undistorted one shows at the returned place
float2 cam_undistort(float2 p)
{
    float4 k = cam_row(6);
    float4 q = cam_row(7);
    int kind = int(cam_row(5).x);
    if (kind == 1)
    {
        float r2 = dot(p, p);
        float s = 1.0 + r2 * (k.x + r2 * (k.y + r2 * k.z));
        float2 o = p * s;
        o.x += 2.0 * q.x * p.x * p.y + q.y * (r2 + 2.0 * p.x * p.x);
        o.y += q.x * (r2 + 2.0 * p.y * p.y) + 2.0 * q.y * p.x * p.y;
        o.x *= 1.0 + q.z * p.x * p.x;  // an anamorphic lens bends the two ways unequally
        o.y *= 1.0 + q.w * p.y * p.y;
        return o;
    }
    if (kind == 2)  // a map: per place of the frame, how far off (in ndc) the light comes from
    {
        int4 mp = int4(cam_row(16));
        float2 u = clamp(float2(p.x * 0.5 + 0.5, p.y / cam_row(1).w * 0.5 + 0.5), 0.0, 1.0) * float2(mp.yz - 1);
        int2 i = min(int2(u), mp.yz - 2);
        float2 f = u - float2(i);
        float2 s = float2(0.0);
        for (int c = 0; c < 4; c++)
        {
            int2 o = int2(c & 1, c >> 1);
            int j = ((i.y + o.y) * mp.y + i.x + o.x) * 2;
            s += float2(cam_num(mp.x, j), cam_num(mp.x, j + 1)) * (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
        }
        return p + s;
    }
    return p;
}

// a point on the aperture (unit size) and its weight
float3 cam_aperture(float2 u)
{
    int4 pic = int4(cam_row(17));
    if (pic.y > 0)  // a picture: brighter places let more light through
    {
        int n = pic.y * pic.z;
        int lo = 0, hi = n;  // the first place whose running sum is over u.x
        for (int k = 0; k < 24 && lo < hi; k++)
        {
            int mid = (lo + hi) / 2;
            if (cam_num(pic.x, mid) > u.x) hi = mid;
            else lo = mid + 1;
        }
        lo = min(lo, n - 1);
        float a = lo > 0 ? cam_num(pic.x, lo - 1) : 0.0, b = cam_num(pic.x, lo);
        float2 in_px = float2((u.x - a) / max(b - a, 1.0e-12), u.y);
        float2 p = (float2(float(lo % pic.y), float(lo / pic.y)) + in_px) / float2(pic.yz) * 2.0 - 1.0;
        return float3(p.x, -p.y, 1.0);
    }
    float blades = cam_row(3).w, turn = cam_row(4).x, curve = cam_row(4).y;
    if (blades < 2.5) return float3(disk_concentric(u.x, u.y), 1.0);
    float step = 2.0 * LENS_PI / blades;
    if (curve <= 0.0)  // straight blades: a triangle of the polygon, then a point in it
    {
        float k = min(floor(u.x * blades), blades - 1.0);
        float s = sqrt(u.x * blades - k), t = u.y;
        float a0 = turn + k * step, a1 = a0 + step;
        return float3(s * ((1.0 - t) * float2(cos(a0), sin(a0)) + t * float2(cos(a1), sin(a1))), 1.0);
    }
    float2 p = disk_concentric(u.x, u.y);
    float a = atan2(p.y, p.x) - turn;
    float m = a - step * floor(a / step) - 0.5 * step;
    float edge = lerp(cos(0.5 * step) / cos(m), 1.0, min(curve, 1.0));
    return float3(p * edge, edge * edge * cam_row(4).w);  // (row 4 w: 1 / the mean of edge^2)
}

CamRay cam_ray(CamIn c)
{
    float4 r0 = cam_row(0), r1 = cam_row(1), r3 = cam_row(3), r4 = cam_row(4), r5 = cam_row(5);
    int kind = int(r0.x);
    CamRay r;
    r.o = float3(0.0);
    r.w = 1.0;
    float2 frame = c.ndc;
    if (kind == 9)
    {
        r = CustomCamera.ray(c);
        r.d = normalize(r.d);
        return r;
    }
    float2 p = cam_undistort(frame) * (1.0 + r5.z * c.hue);  // fringing sideways: red and blue a little larger or smaller
    float3 ap = cam_aperture(c.lens);
    r.w *= ap.z;
    if (r5.y > 0.0)  // cat's eye: the barrel's far rim covers part of the aperture towards the frame's edge
    {
        float2 q = ap.xy + frame / max(length(float2(1.0, r1.w)), 1.0e-6) * r5.y;
        if (dot(q, q) > 1.0) r.w = 0.0;
    }
    float2 at = ap.xy * c.lens_r * float2(r4.z, 1.0);  // the squeeze
    float focus = c.focus * (1.0 + cam_row(5).w * c.hue);
    if (kind <= 1)
    {
        p += r0.zw;  // lens shift
        float3 aim;
        if (kind == 0)
        {
            float3 v = float3(p * c.tan_half, 1.0);
            // the plane in focus: z + tilt . xy = focus
            aim = v * (focus / max(1.0 + dot(r3.xy, v.xy), 1.0e-4));
            r.o = float3(at, 0.0);
            r.d = normalize(c.lens_r > 0.0 ? aim - r.o : v);
            float cz = 1.0 / sqrt(1.0 + dot(v.xy, v.xy));
            r.w *= lerp(1.0, cz * cz * cz * cz, cam_row(8).x);  // natural light falloff
        }
        else
        {
            float2 q = p * r0.y;
            aim = float3(q, focus - dot(r3.xy, q));
            r.o = float3(q + at, 0.0);
            r.d = c.lens_r > 0.0 ? normalize(aim - r.o) : float3(0.0, 0.0, 1.0);
        }
        r.o += r.d * (r1.x / max(r.d.z, 1.0e-4));  // near clip
        return r;
    }
    // panoramas: a direction for every place of the frame
    float4 a = cam_row(9), b = cam_row(10), e = cam_row(11);
    float2 uv = c.uv;
    float3 d = float3(0.0, 0.0, 1.0);
    if (kind == 2)  // equirectangular
    {
        float lat = lerp(a.x, a.y, uv.y), lon = lerp(a.z, a.w, uv.x);
        d = float3(cos(lat) * sin(lon), sin(lat), cos(lat) * cos(lon));
    }
    else if (kind == 3)  // a cube's face with even angles
        d = normalize(float3(tan((uv.x - 0.5) * 0.5 * LENS_PI), tan((uv.y - 0.5) * 0.5 * LENS_PI), 1.0));
    else if (kind == 4)  // a mirror ball seen from far away; its middle shows what the camera looks at, as Blender's
    {
        float2 q = p / min(1.0, r1.w);
        float r2 = dot(q, q);
        if (r2 > 1.0) r.w = 0.0;
        d = float3(2.0 * sqrt(max(1.0 - r2, 0.0)) * q, 1.0 - 2.0 * r2);
    }
    else if (kind >= 5 && kind <= 7)  // fisheyes: the angle off the axis from the distance to the centre
    {
        float th = 0.0, q = length(p);
        if (kind == 5) th = q / min(1.0, r1.w) * b.x * 0.5;
        else
        {
            float mm = q * b.z;  // (b.z: half the sensor's width in mm)
            if (kind == 6) th = mm >= 2.0 * b.y ? 10.0 : 2.0 * asin(mm / (2.0 * b.y));
            else th = -(e.x + mm * (e.y + mm * (e.z + mm * (e.w + mm * b.w))));
        }
        if (abs(th) > 0.5 * b.x + 1.0e-6) r.w = 0.0;
        float2 s = q > 1.0e-9 ? p / q : float2(1.0, 0.0);
        d = float3(s * sin(th), cos(th));
    }
    else if (kind == 8)  // central cylindrical
    {
        float4 cy = cam_row(12);
        float lon = lerp(cy.x, cy.y, uv.x);
        d = normalize(float3(sin(lon), lerp(cy.z, cy.w, uv.y), cos(lon)));
    }
    float4 st = cam_row(13);  // spherical 3D: eye offset (+- half the spacing), convergence (0: parallel), pole merge from, to
    if (st.x != 0.0)
    {
        float off = st.x, lat = abs(asin(clamp(d.y, -1.0, 1.0)));
        if (st.w > st.z)
        {
            float x = clamp((lat - st.z) / (st.w - st.z), 0.0, 1.0);
            off *= cos(x * 0.5 * LENS_PI);
        }
        float h = sqrt(d.x * d.x + d.z * d.z);
        float3 side = h > 1.0e-6 ? float3(d.z / h, 0.0, -d.x / h) : float3(1.0, 0.0, 0.0);
        r.o = side * off;
        if (st.y > 0.0) d = normalize(d * st.y - r.o);
    }
    if (c.lens_r > 0.0)
    {
        float3 u = normalize(cross(abs(d.y) < 0.99 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), d));
        float3 l = u * at.x + cross(d, u) * at.y;
        float3 aim = d * focus;
        d = normalize(aim - l);
        r.o += l;
    }
    r.d = d;
    r.o += d * r1.x;
    return r;
}

// how far camera rays see (far clip), from the ray's own start
float cam_far(float3 d)
{
    float4 r1 = cam_row(1);
    if (r1.y <= 0.0) return 1.0e30;
    return int(cam_row(0).x) <= 1 ? (r1.y - r1.x) / max(d.z, 1.0e-4) : r1.y - r1.x;
}
