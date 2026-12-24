// SPDX-License-Identifier: GPL-3.0-or-later
// FR4 in Slang: the real-time frame's post passes, a port of orrunrender/denoise.py (N6) and display.py (AgX).
// 1. temporal: reproject each pixel's first-hit point into the previous frame (a moving field instance carries it:
//    to_prev per instance), Catmull-Rom over the 4x4 history texels whose surface agrees, accumulate radiance and
//    albedo apart (capped history); writes the screen-space motion vector (the Vector pass) and the demodulated light.
// 2. atrous: edge-aware 5x5 B3 wavelet over the light (normal, plane distance, luminance stops; the luminance stop
//    widens where the history is short); a luminance-blind run of it + clamp_hot cuts hot spots first.
// 3. remod: times the accumulated albedo.  4. display: AgX (or the plain clip) to an RGBA8 image, row 0 at the top;
//    any other OCIO view compiles this module again with OCIO's shader for it (OCIO_VIEW, realtime.py).

static const float ALB_EPS = 0.02;
static const float UNLIT_TOL = 0.05;
static const float MIN_EV = -12.47393;
static const float MAX_EV = 4.026069;

struct Cam
{
    float4 pos;    // w: tan(fov / 2)
    float4 right;
    float4 up;
    float4 fwd;
};

struct PostRes
{
    int width;
    int height;
    StructuredBuffer<float4> accum;  // the frame's radiance (sum of spp samples)
    StructuredBuffer<float4> gb_pos;
    StructuredBuffer<float4> gb_nrm;
    StructuredBuffer<float4> gb_alb;
    StructuredBuffer<int> gb_ins;
    RWStructuredBuffer<float4> h_irr;   // history: radiance, albedo, w = length
    RWStructuredBuffer<float4> h_alb;
    RWStructuredBuffer<float4> h_pos;
    RWStructuredBuffer<float4> h_nrm;
    RWStructuredBuffer<float4> o_irr;   // this frame's temporal result (w = history length)
    RWStructuredBuffer<float4> o_alb;
    RWStructuredBuffer<float2> o_mv;    // motion: previous pixel position - this pixel's (px)
    RWStructuredBuffer<float4> dem;
    RWStructuredBuffer<float4> tmp;
    RWStructuredBuffer<float4> out;
    StructuredBuffer<float4> to_prev;   // per field instance, 3 rows: this frame's world -> last frame's world
    StructuredBuffer<float4> u_sum;     // FR5 still view: the full paths' sum
};
ParameterBlock<PostRes> PR;

struct PassArgs
{
    Cam cur;
    Cam prev;
    int has_prev;
    float inv_spp;
    float max_history;
    float plane_tol;
    int step;
    float sigma_n;
    float sigma_p;
    float sigma_l;
    float hot;
    float gain;
    int agx;
    int src;   // which buffer a pass reads: 0 dem, 1 tmp, 2 out
    int dst;
    int wide;  // clamp_hot: the wide blur's buffer
    float wa;  // blend: weights of the cached sum and of the full paths' sum
    float wb;
};
ConstantBuffer<PassArgs> g_pass;

float luma(float3 c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }
float3 demod(float3 c, float3 a) { return c / (a + ALB_EPS); }

float4 cr_weights(float t)
{
    float t2 = t * t;
    float t3 = t2 * t;
    return float4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}

float4 buf_read(int which, int i)
{
    if (which == 0) return PR.dem[i];
    if (which == 1) return PR.tmp[i];
    return PR.out[i];
}

void buf_write(int which, int i, float4 v)
{
    if (which == 0) PR.dem[i] = v;
    else if (which == 1) PR.tmp[i] = v;
    else PR.out[i] = v;
}

// pixel coordinates (centre = integer + 0) of world point v seen by camera c; z <= 0: behind it
float3 project(Cam c, float3 x, int width, int height)
{
    float3 v = x - c.pos.xyz;
    float z = dot(v, c.fwd.xyz);
    if (z <= 0.0) return float3(0.0, 0.0, -1.0);
    float aspect = float(height) / float(width);
    float sx = dot(v, c.right.xyz) / (z * c.pos.w);
    float sy = dot(v, c.up.xyz) / (z * c.pos.w * aspect);
    return float3((sx + 1.0) * 0.5 * float(width) - 0.5, (1.0 - sy) * 0.5 * float(height) - 0.5, z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void temporal(uint3 tid: SV_DispatchThreadID)
{
    int width = PR.width;
    int height = PR.height;
    if (int(tid.x) >= width || int(tid.y) >= height) return;
    int pix = int(tid.y) * width + int(tid.x);
    float3 x = PR.gb_pos[pix].xyz;
    float3 n = PR.gb_nrm[pix].xyz;
    float3 a = PR.gb_alb[pix].xyz;
    float3 irr = PR.accum[pix].xyz * g_pass.inv_spp;
    bool hit = dot(n, n) > 0.0;
    float3 s_irr = float3(0.0);
    float3 s_alb = float3(0.0);
    float s_len = 0.0;
    float s_w = 0.0;
    float3 xp = x;
    float3 np_ = n;
    float2 mv = float2(0.0);
    if (g_pass.has_prev != 0 && hit)
    {
        int k = PR.gb_ins[pix];
        if (k >= 0)
        {
            float4 m0 = PR.to_prev[3 * k];
            float4 m1 = PR.to_prev[3 * k + 1];
            float4 m2 = PR.to_prev[3 * k + 2];
            xp = float3(dot(m0.xyz, x) + m0.w, dot(m1.xyz, x) + m1.w, dot(m2.xyz, x) + m2.w);
            float3x3 m3 = float3x3(m0.xyz, m1.xyz, m2.xyz);
            // normals by the inverse transpose: rows of the cofactor matrix
            float3 c0 = cross(m3[1], m3[2]);
            float3 c1 = cross(m3[2], m3[0]);
            float3 c2 = cross(m3[0], m3[1]);
            float3 tn = float3(dot(c0, n), dot(c1, n), dot(c2, n));
            if (dot(m3[0], c0) < 0.0) tn = -tn;
            if (length(tn) > 0.0) np_ = normalize(tn);
        }
    }
    if (g_pass.has_prev != 0)
    {
        float3 pp = project(g_pass.prev, xp, width, height);
        if (pp.z > 0.0)
        {
            float fx = pp.x;
            float fy = pp.y;
            // the G-buffer point came from a jittered ray: move the pixel centre by the point's motion instead
            float3 pc = project(g_pass.cur, x, width, height);
            if (pc.z > 0.0)
            {
                fx = fx - (pc.x - float(pix % width));
                fy = fy - (pc.y - float(pix / width));
            }
            mv = float2(fx - float(pix % width), fy - float(pix / width));
            int x0 = int(floor(fx));
            int y0 = int(floor(fy));
            float tx = fx - float(x0);
            float ty = fy - float(y0);
            float dist = length(xp - g_pass.prev.pos.xyz);
            float4 wx = cr_weights(tx);
            float4 wy = cr_weights(ty);
            float b_w = 0.0;
            float3 b_irr = float3(0.0);
            float3 b_alb = float3(0.0);
            float b_len = 0.0;
            int inner_ok = 1;
            for (int k = 0; k < 16; k++)
            {
                int ki = k % 4;
                int kj = k / 4;
                int xi = x0 - 1 + ki;
                int yi = y0 - 1 + kj;
                bool inner = ki >= 1 && ki <= 2 && kj >= 1 && kj <= 2;
                int ok = 0;
                int q = 0;
                if (xi >= 0 && yi >= 0 && xi < width && yi < height)
                {
                    q = yi * width + xi;
                    float3 hn = PR.h_nrm[q].xyz;
                    if (hit)
                    {
                        if (dot(hn, hn) > 0.0 && dot(hn, np_) > 0.9 && abs(dot(PR.h_pos[q].xyz - xp, np_)) < g_pass.plane_tol * dist)
                            ok = 1;
                    }
                    else if (dot(hn, hn) == 0.0)
                    {
                        if (length(PR.h_pos[q].xyz - x) < UNLIT_TOL * dist) ok = 1;
                    }
                }
                if (ok == 1)
                {
                    float w = wx[ki] * wy[kj];
                    float4 hi = PR.h_irr[q];
                    s_irr += hi.xyz * w;
                    s_alb += PR.h_alb[q].xyz * w;
                    s_len += hi.w * w;
                    s_w += w;
                    if (inner)
                    {
                        float bw = (tx * float(ki - 1) + (1.0 - tx) * float(2 - ki)) * (ty * float(kj - 1) + (1.0 - ty) * float(2 - kj));
                        b_irr += hi.xyz * bw;
                        b_alb += PR.h_alb[q].xyz * bw;
                        b_len += hi.w * bw;
                        b_w += bw;
                    }
                }
                else if (inner) inner_ok = 0;
            }
            if (inner_ok == 0 || s_w < 0.5)
            {
                s_irr = b_irr; s_alb = b_alb; s_len = b_len; s_w = b_w;
            }
        }
    }
    float3 oi = irr;
    float3 oa = a;
    float ol = 1.0;
    if (s_w > 0.01)
    {
        s_irr = max(s_irr / s_w, float3(0.0));
        s_alb = max(s_alb / s_w, float3(0.0));
        s_len = s_len / s_w;
        ol = min(s_len + 1.0, g_pass.max_history);
        float t = 1.0 / ol;
        oi = s_irr * (1.0 - t) + irr * t;
        oa = s_alb * (1.0 - t) + a * t;
    }
    PR.o_irr[pix] = float4(oi, ol);
    PR.o_alb[pix] = float4(oa, 0.0);
    PR.o_mv[pix] = mv;
    PR.dem[pix] = float4(demod(oi, oa), 0.0);
}

static const float B3[3] = { 0.375, 0.25, 0.0625 };

[shader("compute")]
[numthreads(8, 8, 1)]
void atrous(uint3 tid: SV_DispatchThreadID)
{
    int width = PR.width;
    int height = PR.height;
    if (int(tid.x) >= width || int(tid.y) >= height) return;
    int pix = int(tid.y) * width + int(tid.x);
    int px = pix % width;
    int py = pix / width;
    float3 c = buf_read(g_pass.src, pix).xyz;
    float3 n = PR.gb_nrm[pix].xyz;
    if (dot(n, n) == 0.0)
    {
        buf_write(g_pass.dst, pix, float4(c, 0.0));
        return;
    }
    float3 x = PR.gb_pos[pix].xyz;
    float dist = length(x - g_pass.cur.pos.xyz);
    float lc = luma(c);
    int step = g_pass.step;
    float sl = g_pass.sigma_l * sqrt(4.0 / max(PR.o_irr[pix].w, 1.0));
    float3 acc = float3(0.0);
    float wsum = 0.0;
    for (int j = -2; j <= 2; j++)
    {
        for (int i = -2; i <= 2; i++)
        {
            int qx = px + i * step;
            int qy = py + j * step;
            if (qx < 0 || qy < 0 || qx >= width || qy >= height) continue;
            int q = qy * width + qx;
            float3 nq = PR.gb_nrm[q].xyz;
            if (dot(nq, nq) == 0.0) continue;
            float kij = B3[abs(i)] * B3[abs(j)];
            float wn = pow(max(dot(n, nq), 0.0), g_pass.sigma_n);
            float wpl = abs(dot(PR.gb_pos[q].xyz - x, n)) / (g_pass.sigma_p * dist * float(step) + 1.0e-9);
            float3 cq = buf_read(g_pass.src, q).xyz;
            float lq = luma(cq);
            float wl = abs(lq - lc) / (sl * 0.5 * (abs(lq) + abs(lc)) + 1.0e-6);
            float w = kij * wn * exp(-wpl - wl);
            acc += cq * w;
            wsum += w;
        }
    }
    buf_write(g_pass.dst, pix, float4(acc / max(wsum, 1.0e-12), 0.0));
}

// Hot spots wider than a pixel: light above hot x a wide, luminance-blind blur around it is cut to that.
[shader("compute")]
[numthreads(8, 8, 1)]
void clamp_hot(uint3 tid: SV_DispatchThreadID)
{
    if (int(tid.x) >= PR.width || int(tid.y) >= PR.height) return;
    int pix = int(tid.y) * PR.width + int(tid.x);
    float3 c = PR.dem[pix].xyz;
    float lc = luma(c);
    float lw = luma(buf_read(g_pass.wide, pix).xyz) * g_pass.hot;
    if (lc > lw && lc > 0.0) c = c * (lw / lc);
    buf_write(g_pass.dst, pix, float4(c, 0.0));
}

// Remodulate light (src) with the accumulated albedo into out; keep the history for the next frame.
[shader("compute")]
[numthreads(8, 8, 1)]
void remod(uint3 tid: SV_DispatchThreadID)
{
    if (int(tid.x) >= PR.width || int(tid.y) >= PR.height) return;
    int pix = int(tid.y) * PR.width + int(tid.x);
    float3 a = PR.o_alb[pix].xyz;
    float3 c = buf_read(g_pass.src, pix).xyz;
    PR.out[pix] = float4(c * (a + ALB_EPS), 0.0);
    PR.h_irr[pix] = PR.o_irr[pix];
    PR.h_alb[pix] = PR.o_alb[pix];
    PR.h_pos[pix] = PR.gb_pos[pix];
    PR.h_nrm[pix] = PR.gb_nrm[pix];
}

// FR5 still view: out = cached sum x wa + full paths' sum x wb (Renderer.frame_device's still blend)
[shader("compute")]
[numthreads(8, 8, 1)]
void blend(uint3 tid: SV_DispatchThreadID)
{
    if (int(tid.x) >= PR.width || int(tid.y) >= PR.height) return;
    int pix = int(tid.y) * PR.width + int(tid.x);
    PR.out[pix] = float4(PR.accum[pix].xyz * g_pass.wa + PR.u_sum[pix].xyz * g_pass.wb, 0.0);
}

// FR5 still view while it has few full paths: the same blend as the denoiser's input (light without albedo) ...
[shader("compute")]
[numthreads(8, 8, 1)]
void still_demod(uint3 tid: SV_DispatchThreadID)
{
    if (int(tid.x) >= PR.width || int(tid.y) >= PR.height) return;
    int pix = int(tid.y) * PR.width + int(tid.x);
    float3 c = PR.accum[pix].xyz * g_pass.wa + PR.u_sum[pix].xyz * g_pass.wb;
    PR.dem[pix] = float4(demod(c, PR.o_alb[pix].xyz), 0.0);
}

// ... and out = the denoised light (src) with its albedo x (1 - gain) + the blend itself x gain
[shader("compute")]
[numthreads(8, 8, 1)]
void still_mix(uint3 tid: SV_DispatchThreadID)
{
    if (int(tid.x) >= PR.width || int(tid.y) >= PR.height) return;
    int pix = int(tid.y) * PR.width + int(tid.x);
    float3 c = PR.accum[pix].xyz * g_pass.wa + PR.u_sum[pix].xyz * g_pass.wb;
    float3 d = buf_read(g_pass.src, pix).xyz * (PR.o_alb[pix].xyz + ALB_EPS);
    PR.out[pix] = float4(lerp(d, c, g_pass.gain), 0.0);
}

// --- display: AgX (Troy Sobotka's design, Wrensch's analytic fit), as display.py ---------------------------------
float contrast1(float x)
{
    float x2 = x * x;
    float x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

float srgb1(float x)
{
    float c = clamp(x, 0.0, 1.0);
    return c <= 0.0031308 ? 12.92 * c : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

float3 agx_display(float3 c)
{
    c = max(c, float3(0.0));
    // row-vector INSET of display.py: out_j = sum_i c_i INSET[i][j]
    float3 v = c.x * float3(0.842479062253094, 0.0423282422610123, 0.0423756549057051)
             + c.y * float3(0.0784335999999992, 0.878468636469772, 0.0784336)
             + c.z * float3(0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    float3 o;
    for (int k = 0; k < 3; k++) o[k] = contrast1(clamp((log2(max(v[k], 1.0e-10)) - MIN_EV) / (MAX_EV - MIN_EV), 0.0, 1.0));
    float3 w = o.x * float3(1.19687900512017, -0.0528968517574562, -0.0529716355144438)
             + o.y * float3(-0.0980208811401368, 1.15190312990417, -0.0980434501171241)
             + o.z * float3(-0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    return float3(srgb1(pow(max(w.x, 0.0), 2.2)), srgb1(pow(max(w.y, 0.0), 2.2)), srgb1(pow(max(w.z, 0.0), 2.2)));
}

struct DisplayArgs
{
    RWTexture2D<float4> img;
    int graded;
    StructuredBuffer<float4> grade;
};
ParameterBlock<DisplayArgs> g_disp;

// The picture settings around the view transform. grade: three rows of a colour matrix (their w: the look's contrast,
// its colour strength, how many entries follow), then that many entries of what a shown value from 0 to 1 becomes.
float3 grade_light(float3 c)
{
    float4 a = g_disp.grade[0], b = g_disp.grade[1], m = g_disp.grade[2];
    c = float3(dot(a.xyz, c), dot(b.xyz, c), dot(m.xyz, c));
    if (a.w != 1.0) c = 0.18 * pow(max(c, 0.0) / 0.18, a.w);
    if (b.w != 1.0)
    {
        c = max(c, 0.0);
        float grey = dot(c, float3(0.2126, 0.7152, 0.0722));
        c = max(grey + (c - grey) * b.w, 0.0);
    }
    return c;
}

float3 grade_shown(float3 d)
{
    int last = int(g_disp.grade[2].w) - 1;
    float3 x = saturate(d) * last;
    int3 i = min(int3(x), last - 1);
    float3 t = x - i;
    return float3(lerp(g_disp.grade[3 + i.x].x, g_disp.grade[4 + i.x].x, t.x), lerp(g_disp.grade[3 + i.y].y, g_disp.grade[4 + i.y].y, t.y),
                  lerp(g_disp.grade[3 + i.z].z, g_disp.grade[4 + i.z].z, t.z));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void display(uint3 tid: SV_DispatchThreadID)
{
    if (int(tid.x) >= PR.width || int(tid.y) >= PR.height) return;
    float3 c = buf_read(g_pass.src, int(tid.y) * PR.width + int(tid.x)).xyz * g_pass.gain;
    if (g_disp.graded != 0) c = grade_light(c);
#ifdef OCIO_VIEW
    float3 d = clamp(ocio_display(float4(c, 1.0)).xyz, 0.0, 1.0);  // ocio.gpu_shader: OCIO's own shader for the view
#else
    float3 d = g_pass.agx == 1 ? agx_display(c) : float3(srgb1(c.x), srgb1(c.y), srgb1(c.z));
#endif
    if (g_disp.graded != 0) d = grade_shown(d);
    g_disp.img[tid.xy] = float4(d, 1.0);
}
