// SPDX-License-Identifier: GPL-3.0-or-later
// First-hit data passes for render_layers (orrunrender/aov.py's aov_kernel, line for line; no splats; FR8 hair only
// in the colour/normal/depth guides, as its preview colour):
// coverage, depth, normal, position, the colour passes (Cycles' closure weight x albedo), AO, smoke alpha over the
// sky, Cryptomatte ids per sample and the FR4 motion of field instances. The camera ray and the AO ray share ONE
// trace call site (the driver inlines each call site).

import res;
import sampler;
import field;
import ground;
import principled;
import lights;
import scene;
import volume;
import glow;
import portal;
import lens;

struct AovRes
{
    StructuredBuffer<int> tri_obj;        // global triangle -> mesh object
    StructuredBuffer<float4> to_prev;     // field instance i: world now -> world at the previous frame, rows 3i..3i+2
    StructuredBuffer<float4> to_next;
    RWStructuredBuffer<float> hits;
    RWStructuredBuffer<float> depth;
    RWStructuredBuffer<float> ao;
    RWStructuredBuffer<float> vol_a;
    RWStructuredBuffer<float4> normal;
    RWStructuredBuffer<float4> position;
    RWStructuredBuffer<float4> albedo;
    RWStructuredBuffer<float4> gloss;
    RWStructuredBuffer<float4> trans;
    RWStructuredBuffer<float4> pos_prev;
    RWStructuredBuffer<float4> pos_next;
    RWStructuredBuffer<int> obj_ids;      // (chunk, npix)
    RWStructuredBuffer<int> mat_ids;
};

struct AovFrame
{
    float4 cam_pos;    // w: tan(fov / 2)
    float4 cam_right;  // w: AO distance
    float4 cam_up;     // w: thin-lens radius (0 = pinhole)
    float4 cam_fwd;    // w: focus distance
    int width;
    int height;
    int sample0;
    int n_samples;
    int seed;
    int n_mesh_obj;
    int has_vol;
    int pix0;   // this dispatch's first pixel (row-major): a slice of the frame, so no dispatch runs long (Windows TDR)
    int pix_n;  // its pixel count
    int row_stride;  // as film.slang's FilmFrame
    int4 whole;
    int has_glow;  // particles and curves (glow.slang)
    int has_vis;     // some things are hidden from the camera (g_vis)
    int has_portal;  // (portal.slang) the passes show what is seen through them, at the distance it seems
};

ParameterBlock<AovRes> A;
uniform ConstantBuffer<AovFrame> g_aov;

void add3(RWStructuredBuffer<float4> b, int i, float3 v) { b[i] = b[i] + float4(v, 0.0); }

[shader("compute")]
[numthreads(64, 1, 1)]
void aov_main(uint3 tid: SV_DispatchThreadID)
{
    AovFrame fr = g_aov;
    g_time = 0.5;  // motion blur: the passes (depth, normal, mattes) show things where they are on the frame
    int width = fr.width;
    int height = fr.height;
    int npix = width * height;
    int pix = int(tid.y * R.g_dispatch_w + tid.x) + fr.pix0;
    if (pix >= min(npix, fr.pix0 + fr.pix_n)) return;
    if (fr.row_stride > 1) pix = (((pix / width) * fr.row_stride) % height) * width + pix % width;
    int px = pix % width;
    int py = pix / width;
    int wpix = fr.whole.z > 0 ? (py + fr.whole.y) * fr.whole.z + px + fr.whole.x : pix;  // as film.slang's
    int wnum = fr.whole.z > 0 ? fr.whole.z * fr.whole.w : npix;
    float aspect = float(height) / float(width);
    float tan_half = fr.cam_pos.w;
    float3 cam_pos = fr.cam_pos.xyz;
    float3 cam_fwd = fr.cam_fwd.xyz;
    float ao_dist = fr.cam_right.w;
    for (int s = 0; s < fr.n_samples; s++)
    {
        uint rng = rand_init(uint(fr.seed + 7919), uint((fr.sample0 + s) * wnum + wpix));
        CamIn ci = (CamIn)0;
        float j1 = randf(rng), j2 = randf(rng);  // (left to right, as two calls in the lines below were)
        float sx = (float(px) + j1) / float(width) * 2.0 - 1.0;
        float sy = 1.0 - (float(py) + j2) / float(height) * 2.0;
        float3 d = normalize(cam_fwd + fr.cam_right.xyz * (sx * tan_half) + fr.cam_up.xyz * (sy * tan_half * aspect));
        A.obj_ids[s * npix + pix] = -1;
        A.mat_ids[s * npix + pix] = -1;
        float3 ro = cam_pos;
        if (fr.cam_up.w > 0.0)  // depth of field (draws only then, so pinhole AOVs keep their numbers)
        {
            float u_l1 = randf(rng);
            float u_l2 = randf(rng);
            thin_lens(ro, d, cam_fwd, fr.cam_right.xyz, fr.cam_up.xyz, fr.cam_up.w, fr.cam_fwd.w, u_l1, u_l2);
        }
        float reach = 1.0e30;
        if (CAM_X)
        {
            cam_place(px, py, cam_jitter(float2(j1, j2)), ci.ndc, ci.uv);
            float u_l1 = randf(rng);
            float u_l2 = randf(rng);
            ci.lens = float2(u_l1, u_l2);
            ci.time = 0.5;
            ci.tan_half = tan_half;
            ci.lens_r = fr.cam_up.w;
            ci.focus = fr.cam_fwd.w;
            CamRay cr = cam_ray(ci);
            ro = cam_pos + fr.cam_right.xyz * cr.o.x + fr.cam_up.xyz * cr.o.y + cam_fwd * cr.o.z;
            d = normalize(fr.cam_right.xyz * cr.d.x + fr.cam_up.xyz * cr.d.y + cam_fwd * cr.d.z);
            reach = cr.w > 0.0 ? cam_far(cr.d) : 0.0;
        }
        float3 eye = ro;
        float3 rd = d;
        float tmax = reach;
        float3 d0 = d;
        float gone = 0.0, shrink = 1.0;  // through portals: how far the ray seems to have come, and this side's scale
        if (fr.has_portal != 0)
        {
            float at = 0.0;
            for (int j = 0; j < 16; j++)
            {
                Hit hp = scene_query(ro, rd, at, 1.0e30, 0);
                PortalHit ph = portal_trace(ro, rd, at, hp.kind == 0 ? 1.0e30 : hp.t);
                if (ph.i < 0) break;
                gone += ph.t * shrink;
                shrink /= portal_scale(ph.i);
                ro = portal_point(ph.i, ro + rd * ph.t);
                rd = portal_turn(ph.i, rd);
                at = RAY_EPS;
            }
            eye = ro;
            d = rd;
        }
        int skip = -1;  // FR8: the fibre an AO ray leaves (from exactly its surface)
        for (int k = 0; k < 2; k++)  // k = 0 the camera ray, k = 1 the AO ray
        {
            rng = rand_pcg(rng);  // trace(..., wp.randi(rng), ...)
            g_hair_skip = skip;  // FR8: fibres show in the guides and shade AO
            // on past what the camera does not see. One call of scene_query in one loop: a second one is inlined too, and
            // doubled this program's compile time
            Hit h = hit_none(tmax);
            float past = 0.0;
            for (int j = 0; ; j++)
            {
                g_sheet_back = past > 0.0 && h.kind == 1 ? 1.0e-5 : 0.0;
                h = scene_query(ro + rd * past, rd, skip >= 0 || j > 0 ? 0.0 : RAY_EPS, tmax - past, 0);
                if (k != 0 || j >= 256 || h.kind == 0) break;
                if (R.g_thin != 0 && h.kind == 1)  // a card whose holes only the picture knows (opacity 0 here): what is behind it
                {
                    int cp = R.g_mat_pidx[R.g_tris[h.prim].w];
                    if (cp >= 0 && R.g_pmats[cp].opacity <= 0.0)
                    {
                        past += h.t + 1.0e-5;
                        continue;
                    }
                }
                if (fr.has_vis == 0) break;
                int row = h.kind == 4 ? int(R.g_st_hair2[R.g_st_curve[h.prim]].w)
                                      : 1 + (h.kind == 3 ? R.g_inst[h.prim].mat : R.g_tris[h.prim].w);
                if ((R.g_vis[row].x & 1) == 0) break;
                if (h.kind == 4) g_hair_skip = h.prim;
                past += h.t + (h.kind == 4 ? 0.0 : 1.0e-5);
            }
            g_sheet_back = 0.0;
            if (h.kind != 0) h.t += past;
            GlowHit gh;
            gh.prim = -1;
            if (fr.has_glow != 0)
                gh = glow_trace(ro, rd, skip >= 0 ? 0.0 : RAY_EPS, h.kind == 0 ? tmax : h.t, k == 1, k == 1);
            if (k == 1)
            {
                if (h.kind == 0 && gh.prim < 0) A.ao[pix] = A.ao[pix] + 1.0;
                break;
            }
            if (gh.prim >= 0)  // a particle or a curve: a surface with its colour (energy surfaces are see-through: none)
            {
                float3 xg = eye + gh.t * d;
                float3 ngl = dot(gh.normal, d) > 0.0 ? -gh.normal : gh.normal;
                add3(A.albedo, pix, R.g_gl_c[gh.prim].xyz);
                A.hits[pix] = A.hits[pix] + 1.0;
                A.depth[pix] = A.depth[pix] + (fr.has_portal != 0 ? (gone + gh.t * shrink) * dot(d0, cam_fwd) : dot(xg - cam_pos, cam_fwd));
                add3(A.normal, pix, ngl);
                add3(A.position, pix, xg);
                add3(A.pos_prev, pix, xg);
                add3(A.pos_next, pix, xg);
                float g1 = randf(rng);
                float g2 = randf(rng);
                ro = xg + ngl * RAY_EPS;
                rd = onb_cosine(ngl, g1, g2);
                tmax = ao_dist;
                continue;
            }
            if (h.kind == 0)
            {
                if (fr.has_vol != 0)  // FR6: smoke in front of the sky counts in alpha by its opacity (as Cycles)
                {
                    float4 tv = vol_shadow(eye, d, 1.0e30, vol_col4(float4(0.0), 0), vol_k4(float4(0.0), 0),
                                           randi(rng));
                    A.vol_a[pix] = A.vol_a[pix] + 1.0 - clamp((tv.x + tv.y + tv.z) / 3.0, 0.0, 1.0);
                }
                break;
            }
            float3 x = eye + h.t * d;
            float3 n = h.normal;
            if (h.kind == 4)  // FR8: a fibre: its pigment's preview colour (a glossy closure, as film mode's passes) and normal
            {
                float3 nf = dot(n, d) > 0.0 ? -n : n;
                add3(A.gloss, pix, exp(-4.0 * R.g_st_hair[R.g_st_curve[h.prim]].xyz));
                A.hits[pix] = A.hits[pix] + 1.0;
                A.depth[pix] = A.depth[pix] + (fr.has_portal != 0 ? (gone + h.t * shrink) * dot(d0, cam_fwd) : dot(x - cam_pos, cam_fwd));
                add3(A.normal, pix, nf);
                add3(A.position, pix, x);
                add3(A.pos_prev, pix, x);
                add3(A.pos_next, pix, x);
                float v1 = randf(rng);
                float v2 = randf(rng);
                ro = x;  // the AO ray leaves the fibre from its surface and skips its piece
                rd = onb_cosine(nf, v1, v2);
                tmax = ao_dist;
                skip = h.prim;
                continue;
            }
            FieldShade fs;
            fs.ok = 0;
            fs.inst = -1;
            int m;
            if (h.kind == 1)
            {
                m = R.g_tris[h.prim].w;
                A.obj_ids[s * npix + pix] = A.tri_obj[h.prim];
            }
            else  // FR1: a field instance; its object id comes after the meshes'
            {
                m = R.g_inst[h.prim].mat;
                A.obj_ids[s * npix + pix] = fr.n_mesh_obj + h.prim;
            }
            A.mat_ids[s * npix + pix] = m;
            float3 alb = R.g_mat_albedo[m].xyz;
            int pid = R.g_mat_pidx[m];
            float sssw = R.g_mat_sss[m].x;
            if (h.kind == 3)
            {
                if (FIELD_GROUND) s_gd_foot = gd_foot(0, h.t, 2.0 * tan_half / float(width));
                fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm, h.tet)  // FR9: a shell's map
                                : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);  // FR2: the field's tiles
                if (fs.ok == 1) alb = shade_colour(fs, alb);
            }
            int back = 0;
            if (dot(n, d) > 0.0)
            {
                n = -n;
                back = 1;
            }
            float3 ng = n;
            if (h.kind == 3)  // FR3: the surface actually hit (new rays leave on its side); the smooth or tile normal shades
            {
                FieldNormals fnr = field_normals(h.fg, h.normal, fs, d);
                ng = fnr.ng;
                n = fnr.n;
            }
            else if (h.kind == 1 && R.g_has_vn != 0) n = mesh_shading_normal(h.prim, x, ng, d);
            if (pid >= 0)  // colour passes, as Cycles' surface_shader_diffuse / _glossy / _transmission
            {
                PMat pm = R.g_pmats[pid];
                if (fs.ok == 1)
                {
                    float2 rmv = shade_roughmetal(fs, pm.roughness, pm.metallic);
                    pm.roughness = rmv.x;
                    pm.metallic = rmv.y;
                    pm.spec_level *= s_shine;
                    float4 anv = shade_aniso(fs);  // painted marks: the lobe along them
                    if (anv.w >= 0.0) pm.aniso = anv.w;  // the tiles' 0 (painted isotropic) wins too
                    if (anv.w > 0.0) { pm.ax_x = anv.x; pm.ax_y = anv.y; pm.ax_z = anv.z; }
                }
                Closures cl = closures_setup(pm, c4(alb), R.g_p_spec[pid], R.g_p_coat[pid], R.g_p_sheen[pid], sssw, n,
                                             -d, back);
                add3(A.albedo, pix, cl.col_d.xyz);
                add3(A.gloss, pix, cl.col_g.xyz);
                add3(A.trans, pix, cl.col_t.xyz);
            }
            else
                add3(A.albedo, pix, alb);
            A.hits[pix] = A.hits[pix] + 1.0;
            A.depth[pix] = A.depth[pix] + (fr.has_portal != 0 ? (gone + h.t * shrink) * dot(d0, cam_fwd) : dot(x - cam_pos, cam_fwd));
            add3(A.normal, pix, n);
            add3(A.position, pix, x);
            float3 xp = x;  // FR4: where the point is at the previous / next frame (a field instance with motion carries it)
            float3 xn = x;
            if (h.kind == 3)
            {
                float4 x1 = float4(x, 1.0);
                int r = 3 * h.prim;
                xp = float3(dot(A.to_prev[r], x1), dot(A.to_prev[r + 1], x1), dot(A.to_prev[r + 2], x1));
                xn = float3(dot(A.to_next[r], x1), dot(A.to_next[r + 1], x1), dot(A.to_next[r + 2], x1));
                if (h.tet >= 0)  // FR9: a posed body moves point by point
                {
                    xp = shell_moved(h.tet, x, 1);
                    xn = shell_moved(h.tet, x, 0);
                }
            }
            add3(A.pos_prev, pix, xp);
            add3(A.pos_next, pix, xn);
            float u1 = randf(rng);  // render.py draws them left to right
            float u2 = randf(rng);
            ro = x + ng * RAY_EPS;
            rd = onb_cosine(ng, u1, u2);
            tmax = ao_dist;
        }
    }
}
