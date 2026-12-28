// SPDX-License-Identifier: GPL-3.0-or-later
// FR4 in Slang: one frame of light-cache updates (render.py cache_update_kernel, field sites). Per entry, `rays` x
// (sun next-event estimation + one cosine ray that reads the cache where it lands), blended into the entry's moving
// average. N9: past young entries (fewer than young_cnt updates) the cosine path goes on (NEE + another bounce, up to
// YOUNG_DEPTH); each ray starts at one of the entry's own surface samples, weighted by whether the camera sees it.

import res;
import field;
import ground;
import principled;
import pt;
import sampler;
import rt;
import lights;

static const int YOUNG_DEPTH = 4;

struct UpdateArgs
{
    int rays;
    int seed;
    float alpha_min;
    int young_cnt;
    int view_w;       // 1: weight each ray by whether the camera sees its start point
    float4 cam_pos;
    uint dispatch_w;
    int first;        // this frame's part of the sites: from here on, wrapping round
    int count;
};
ParameterBlock<UpdateArgs> g_upd;

struct Site
{
    float3 x;
    float3 n;
    float3 o;
    float patch;
};

Site field_site(int inst, int b, int j)
{
    InstInfo ii = R.g_inst[inst];
    float c = R.g_store[ii.store].cell;
    float3 lp = R.g_blo[b].xyz + RT.f_s_p[j].xyz * c;
    float4 m0 = RT.f_o2w[3 * inst];
    float4 m1 = RT.f_o2w[3 * inst + 1];
    float4 m2 = RT.f_o2w[3 * inst + 2];
    Site s;
    s.x = float3(dot(m0.xyz, lp) + m0.w, dot(m1.xyz, lp) + m1.w, dot(m2.xyz, lp) + m2.w);
    float3 nl = RT.f_s_n[j].xyz;
    s.n = to_world(ii, nl, float3(0.0, 0.0, 1.0));
    float3 vc = nl * c;
    float cw = length(float3(dot(m0.xyz, vc), dot(m1.xyz, vc), dot(m2.xyz, vc)));
    s.o = s.x + s.n * max(RAY_EPS, 0.05 * cw);
    s.patch = cw * 8.0 / float(max(RT.res, 1));
    return s;
}

// Diffuse colour the update shades a hit with: base colour (tiles) x (1 - metallic) x (1 - transmission).
float3 surface_diffuse(FieldHit h)
{
    int m = R.g_inst[h.inst].mat;
    if (FIELD_GROUND) s_gd_foot = GD_SPREAD * h.t;
    FieldShade fs = field_shade(h.inst, h.b, h.p, h.nl, h.normal);
    float3 alb = shade_colour(fs, R.g_mat_albedo[m].xyz);
    int pid = R.g_mat_pidx[m];
    if (pid >= 0)
    {
        PMat pm = R.g_pmats[pid];
        float metal = pm.metallic;
        if (fs.ok == 1) metal = shade_roughmetal(fs, pm.roughness, pm.metallic).y;
        alb = alb * ((1.0 - metal) * (1.0 - pm.transmission));
    }
    return alb;
}

// The same for a mesh material (no tiles)
float3 mesh_diffuse(int m)
{
    float3 alb = R.g_mat_albedo[m].xyz;
    int pid = R.g_mat_pidx[m];
    if (pid >= 0)
    {
        PMat pm = R.g_pmats[pid];
        alb = alb * ((1.0 - pm.metallic) * (1.0 - pm.transmission));
    }
    return alb;
}

float3 sun_nee(float4 ul, float3 o, float3 n, out float lum_un, out float lum_sh)
{
    lum_un = 0.0;
    lum_sh = 0.0;
    LampSample ls = sun_dir_sample(ul.xy, o, o, float3(0.0), 1.0);
    float cos_x = dot(n, ls.wi);
    if (!(ls.pdf > 0.0 && cos_x > 0.0)) return float3(0.0);
    float3 un = g_frame.sun_rgb.xyz * (cos_x / ls.pdf);
    float tr = transmittance(ls.o, ls.wi, ls.dist * (1.0 - 1.0e-4), -1);
    lum_un = 0.2126 * un.x + 0.7152 * un.y + 0.0722 * un.z;
    lum_sh = lum_un * tr;
    return un * tr;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cache_update(uint3 tid: SV_DispatchThreadID)
{
    int t = int(tid.y * g_upd.dispatch_w + tid.x);
    if (t >= g_upd.count) return;
    t += g_upd.first;
    if (t >= RT.n_sites) t -= RT.n_sites;
    int2 site = RT.u_site[t];
    int inst = site.x;
    int sg = RT.f_soff[inst] + site.y;
    int s0 = RT.f_s_off[sg];
    int ns = max(RT.f_s_off[sg + 1] - s0, 1);
    int b = RT.f_brick[sg];
    int k = RT.f_ibase[inst] + site.y;
    uint rng = rand_init(uint(g_upd.seed), uint(t));
    float3 env = g_frame.env.xyz;
    float3 e = float3(0.0);
    float3 ei = float3(0.0);
    float su = 0.0;
    float ss = 0.0;
    float wsum = 0.0;
    for (int r = 0; r < g_upd.rays; r++)
    {
        rng = rand_pcg(rng);
        Site fsite = field_site(inst, b, s0 + int(rng % uint(ns)));
        float3 n = fsite.n;
        float3 origin = fsite.o;
        float wr = 1.0;
        if (g_upd.view_w != 0)
        {
            float3 wv = g_upd.cam_pos.xyz - origin;
            wv = wv / max(length(wv), 1.0e-30);
            if (dot(wv, n) <= 0.0) wv = n;
            wr = max(transmittance(origin, wv, 3.0 * fsite.patch, -1), 1.0e-3);
        }
        float4 ul = float4(randf(rng), randf(rng), randf(rng), randf(rng));
        float sur, ssr;
        float3 er = sun_nee(ul, origin, n, sur, ssr);
        er += tri_direct(float4(randf(rng), randf(rng), 0.0, randf(rng)), origin, n) * PI;  // lamps, emissive meshes
        // the cosine ray reads the cache where it lands; past a young entry (or a hit with no entry) it goes on
        float3 eir = float3(0.0);
        float3 po = origin;
        float3 pn = n;
        float3 thr = float3(1.0);
        for (int depth = 0; depth <= YOUNG_DEPTH; depth++)
        {
            float3 dd = onb_cosine(pn, randf(rng), randf(rng));
            // thin glass panes: straight through, tinted (pt.slang thin_pass), up to THIN_MAX of them (one
            // field_trace call site: drivers inline each one)
            FieldHit h;
            float3 pr = po;
            float tmin_r = RAY_EPS;
            bool go = true;
            for (int k = 0; k <= THIN_MAX; k++)
            {
                if (go)
                {
                    h = field_trace(pr, dd, tmin_r, 1.0e30, k > 0 ? THIN_STEP : 0.0);
                    float3 tp = thin_pass(h.tri, h.cp, dd);
                    if (k < THIN_MAX && tp.x + tp.y + tp.z > 0.0)
                    {
                        thr *= tp;
                        pr = pr + dd * (h.t + THIN_STEP);  // triangles ignore tmin: move the origin
                        tmin_r = 0.0;
                    }
                    else go = false;
                }
            }
            if (h.inst < 0 && h.tri < 0)
            {
                eir += thr * sky_rgb(dd, env) * PI;
                break;
            }
            float3 xh = pr + h.t * dd;
            int ce = -1;
            float3 dif;
            float3 nh;
            float3 ngh;
            if (h.tri >= 0)  // a mesh: no cache entry, the path goes on
            {
                dif = mesh_diffuse(R.g_tris[h.tri].w);
                nh = copy_normal(h.tri, h.cp);
                ngh = nh;
            }
            else
            {
                ce = field_entry(h.inst, h.b, h.p, h.nl, h.ng, dd);
                dif = surface_diffuse(h);
                nh = h.normal;
                ngh = h.ng;
            }
            if (ce >= 0)
            {
                float4 ec = RT.e[ce];
                if (ec.w >= float(g_upd.young_cnt) || depth == YOUNG_DEPTH)
                {
                    eir += thr * dif * ec.xyz;
                    break;
                }
            }
            thr = thr * dif;
            if (max(thr.x, max(thr.y, thr.z)) <= 0.0) break;
            if (dot(nh, dd) > 0.0) nh = -nh;
            if (dot(ngh, dd) > 0.0) ngh = -ngh;
            pn = nh;
            po = xh + ngh * RAY_EPS;
            float4 uh = float4(randf(rng), randf(rng), randf(rng), randf(rng));
            float a_, b_;
            eir += thr * sun_nee(uh, po, nh, a_, b_);
            if (R.g_lamps[0].n_lights > 0)
                eir += thr * tri_direct(float4(randf(rng), randf(rng), 0.0, randf(rng)), po, nh) * PI;
        }
        e += er * wr;
        ei += eir * wr;
        su += sur * wr;
        ss += ssr * wr;
        wsum += wr;
    }
    // moving averages of the weighted sums and of the weight, kept as their ratio (N9)
    float4 eo = RT.e[k];
    float4 eio = RT.ei[k];
    float2 so = RT.sus[k];
    float cnt = eo.w + 1.0;
    float w = max(1.0 / cnt, g_upd.alpha_min);
    float inv = 1.0 / float(g_upd.rays);
    float old = eio.w * (1.0 - w);
    float den = max(old + wsum * inv * w, 1.0e-30);
    RT.e[k] = float4((eo.xyz * old + (e + ei) * (inv * w)) / den, cnt);
    RT.ei[k] = float4((eio.xyz * old + ei * (inv * w)) / den, den);
    RT.sus[k] = float2((so.x * old + su * (inv * w)) / den, (so.y * old + ss * (inv * w)) / den);
}
