// Ground and rock surfaces: a store's bricks mix scanned layers by weights (orrunrender/ground.py, whose numpy twin
// must give the same numbers: tests/test_slang_ground.py). Read in one place, field.slang field_shade_nm.
import res;

extern static const bool FIELD_GROUND = false; // linked true only for scenes with such a store (renderer.py link_mode)

static const float GD_HEX = 2.0;
static const float GD_DEPTH = 0.15;
static const float GD_CUT = 0.02;
static const float GD_TINT = 1.6;
static const float GD_CRAG_MEAN = 0.5;
static const float GD_GEO_CELLS = 1.5;

// World metres a pixel covers at the hit, set by the drivers before they shade it (0: the finest texels).
static float s_gd_foot = 0.0;
static const float GD_SPREAD = 0.1; // how fast the footprint of a bounced ray grows

float gd_foot(int bounce, float t, float px) { return bounce == 0 ? t * px : s_gd_foot + GD_SPREAD * t; }

struct GroundAt
{
    float3 c;      // linear colour
    float rough;
    float3 g;      // gradient of the height the bricks do not hold (local, metres a metre)
    float h;       // the whole height, metres (for tests: shading needs only its gradient)
};

float2 gd_hash(int2 c, int k)
{
    uint h = (uint(c.x) * 0x8DA6B343u) ^ (uint(c.y) * 0xD8163841u) ^ (uint(k) * 0xCB1AB31Fu);
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return float2(float(h & 0xFFFFu), float(h >> 16)) * (1.0 / 65536.0);
}

float2 gd_slope(float4 v)
{
    float2 xy = v.xy * 2.0 - 1.0;
    return xy / sqrt(max(1.0 - dot(xy, xy), 0.02));
}

static const float GD_CRYSTAL = 0.0005; // the smallest crystal that shows alone, metres
static const float GD_GLINT_FAR = 0.02;  // a footprint too wide to tell crystals apart, metres
static const float GD_GLINT_ROUGH = 0.15;

// Snow's crystals: a few, one to a cell about a pixel wide, are turned their own way and mirror the light like ice does. share: how much
// of the surface is snow. (ground.py ``crystals`` gives the same.)
void gd_crystals(float glint, float share, float3 pl, float foot, inout float rough, inout float3 g)
{
    if (foot <= 0.0 || foot >= GD_GLINT_FAR) return;
    int lv = max(int(ceil(log2(foot / GD_CRYSTAL))), 0);
    int3 c = int3(floor(pl / (GD_CRYSTAL * exp2(float(lv)))));
    int k = c.z * 64 + lv;
    float2 u = gd_hash(c.xy, k * 4 + 1);
    if (u.x >= glint * share) return;
    float2 v = gd_hash(c.xy, k * 4 + 2);
    g += (float3(u.y, v.x, v.y) * 2.0 - 1.0) * 0.3;
    rough = lerp(GD_GLINT_ROUGH, rough, foot / GD_GLINT_FAR);
}

// The eight weights at in-brick cell coordinates p (0..8) of level-0 row b
void gd_weights(GroundStore gs, int b, float3 p, out float w[8])
{
    float3 q = clamp(p * 0.5, 0.0, 4.0);
    int3 i = min(int3(q), int3(3));
    float3 f = q - float3(i);
    for (int k = 0; k < 8; k++) w[k] = 0.0;
    uint row = uint(gs.first + b - gs.base) * 250u;
    for (int c = 0; c < 8; c++)
    {
        int3 o = int3(c & 1, (c >> 1) & 1, c >> 2);
        float3 t = lerp(1.0 - f, f, float3(o));
        float a = t.x * t.y * t.z * (1.0 / 255.0);
        int3 j = i + o;
        uint at = row + uint(((j.z * 5 + j.y) * 5 + j.x) * 2);
        uint2 v = uint2(R.g_gd_w[at], R.g_gd_w[at + 1u]);
        for (int k = 0; k < 4; k++)
        {
            w[k] += a * float((v.x >> (8 * k)) & 0xFFu);
            w[k + 4] += a * float((v.y >> (8 * k)) & 0xFFu);
        }
    }
}

// pl: the hit in the store's metres; n: its local normal; foot: metres a pixel covers there
GroundAt gd_eval(int gi, int b, float3 p, float3 pl, float3 n, float foot)
{
    GroundStore gs = R.g_gd_store[gi];
    float w[8];
    gd_weights(gs, b, p, w);
    float tot = 0.0;
    for (int k = 0; k < gs.n; k++) tot += w[k];
    float up = w[7];
    float2 side = n.xy * n.xy;
    side = side * side + 1.0e-6;
    side /= side.x + side.y;
    float3 pr = float3(side * (1.0 - up), up);
    pr = lerp(pr, float3(0.0), float3(pr < GD_CUT));
    pr /= pr.x + pr.y + pr.z;
    float3 lc[6];
    float3 lg[6];
    float lr[6];
    float lh[6];
    float ls[6];
    float lm[6];
    float top = 0.0;
    [loop]
    for (int k = 0; k < 6; k++)
    {
        lc[k] = float3(0.0);
        lg[k] = float3(0.0);
        lr[k] = 0.0;
        lh[k] = 0.0;
        ls[k] = 0.0;
        lm[k] = 0.0;
        float wk = k < gs.n ? w[k] / max(tot, 1.0e-9) : 0.0;
        if (wk <= GD_CUT) continue;
        GroundLayer la = R.g_gd_layer[gs.pal + k];
        float2 over = float2(0.0);  // the crag's light and height
        [loop]
        for (int o = 0; o < 2; o++)
        {
            if (o == 1 && la.inv2 <= 0.0) break;
            int tex = o == 0 ? la.tex : la.tex2;
            float inv_m = o == 0 ? la.inv_m : la.inv2;
            float texel = o == 0 ? la.texel : la.texel2;
            float tall = o == 0 ? la.height : la.height2;
            float lod = foot > 0.0 ? max(log2(foot / texel), 0.0) : 0.0;
            float lod_geo = gs.cell > 0.0 ? max(log2(gs.cell * GD_GEO_CELLS / texel), 0.0) : 99.0;
            [loop]
            for (int a = 0; a < 3; a++)
            {
                if (pr[a] <= 0.0) continue;
                float2 uv = (a == 0 ? float2(pl.y, -pl.z) : (a == 1 ? float2(pl.x, -pl.z) : float2(pl.x, -pl.y))) * inv_m;
                float2 st = uv * GD_HEX;
                float2 sk = float2(st.x - st.y * 0.57735026919, st.y * 1.15470053838);
                float2 fl = floor(sk);
                int2 ij = int2(fl);
                float2 fr = sk - fl;
                float fz = 1.0 - fr.x - fr.y;
                int s = fz < 0.0 ? 1 : 0;
                float s2 = float(2 * s - 1);
                float3 tw = max(float3(-fz * s2, float(s) - fr.y * s2, float(s) - fr.x * s2), 0.0);
                float3 t2 = tw * tw;
                tw = t2 * t2 * t2 * tw;
                tw /= tw.x + tw.y + tw.z;
                [loop]
                for (int q = 0; q < 3; q++)
                {
                    if (tw[q] < 1.0e-4) continue;
                    int2 c = q == 0 ? ij + int2(s, s) : (q == 1 ? ij + int2(s, 1 - s) : ij + int2(1 - s, s));
                    float3 at = float3(uv + gd_hash(c, 3 * k + a + 18 * o), float(tex));
                    float4 ca = R.g_gd_ca.SampleLevel(R.g_gd_smp, at, lod);
                    float4 nr = R.g_gd_nr.SampleLevel(R.g_gd_smp, at, lod);
                    float f = tw[q] * pr[a];
                    float2 sl = gd_slope(nr);
                    if (lod_geo <= lod) sl = float2(0.0);  // the bricks already hold all of it
                    else if (lod_geo < 90.0) sl -= gd_slope(R.g_gd_nr.SampleLevel(R.g_gd_smp, at, lod_geo));
                    if (o == 0)
                    {
                        lc[k] += ca.xyz * f;
                        lh[k] += ca.w * f;
                        lr[k] += nr.z * f;
                    }
                    else over += float2(ca.x, ca.w) * f;
                    lg[k] += (a == 0 ? float3(0.0, sl.x, -sl.y) : (a == 1 ? float3(sl.x, 0.0, -sl.y) : float3(sl.x, -sl.y, 0.0)))
                             * (f * tall);
                }
            }
        }
        if (la.inv2 > 0.0) lc[k] *= max(1.0 + la.light2 * (over.x / GD_CRAG_MEAN - 1.0), 0.0);
        else over.y = la.mean2;
        lc[k] *= la.tint;
        lm[k] = (lh[k] - la.mean) * la.amp + (over.y - la.mean2) * la.amp2;
        ls[k] = wk * (1.0 + lh[k]);
        top = max(top, ls[k]);
    }
    GroundAt r;
    r.c = float3(0.0);
    r.rough = 0.0;
    r.g = float3(0.0);
    r.h = 0.0;
    float cut = max(top - GD_DEPTH, 0.0);
    float sum = 0.0;
    float snow = 0.0;
    for (int k = 0; k < 6; k++)
    {
        float s = max(ls[k] - cut, 0.0);
        if (s <= 0.0) continue;
        sum += s;
        r.c += lc[k] * s;
        r.rough += lr[k] * s;
        r.g += lg[k] * s;
        r.h += lm[k] * s;
        if (k == gs.gl_k) snow = s;
    }
    if (sum > 0.0)
    {
        r.c /= sum;
        r.rough /= sum;
        r.g /= sum;
        r.h /= sum;
        if (gs.glint > 0.0) gd_crystals(gs.glint, snow / sum, pl, foot, r.rough, r.g);
    }
    r.c = clamp(r.c * exp2((w[6] - 0.5) * GD_TINT), 0.0, 1.0);
    return r;
}
