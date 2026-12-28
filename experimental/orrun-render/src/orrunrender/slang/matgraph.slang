// SPDX-License-Identifier: GPL-3.0-or-later
// Looks made of nodes (orrunrender/matgraph.py), film mode. film.slang includes this file when a material has a graph; the
// functions mg_cover and mg_lobe, written for the graphs of the scene, stand after it. A graph is a list of lobes with
// weights, light it gives and light it lets through. A hit keeps one lobe, picked by weight, and shades it with the
// Principled code (principled.slang), so sampling, light samples and subsurface walks are the ones every material has.

// what a graph may read at a hit
struct MgIn
{
    float3 P;      // world position
    float3 N;      // shading normal, towards the viewer
    float3 G;      // geometric normal, towards the viewer
    float3 V;      // towards where the ray came from
    float back;    // 1: the ray met the back
    float dist;    // how far the ray came
    float step;    // a small step along the surface, for slopes (bump)
    int4 depth;    // bounces, diffuse, glossy, transmission
    int kind;      // the ray: 0 camera, 1 diffuse, 2 glossy, 3 mirror sharp, 4 through glass, 5 through a volume; 8 shadow
    int passed;    // see-through surfaces it went through
    float3 cd;     // the object's own colour (a field's painted tiles)
    float2 rm;     // roughness, metallic of the tiles
    float3 bary;   // where in the triangle
    int tri;       // -1: not a mesh
    int cp;        // the mesh copy (Hit.cp)
    int m;
    int u;         // first number of this material in g_mg_u
};

struct MgPath
{
    int4 depth;
    int kind;
    int passed;
};

struct MgCover
{
    int pick;      // the lobe; -1 none
    float3 w;      // its weight over its chance
    float3 emit;
    float3 through;
#if MG_MANY > 1
    int n;             // how many lobes light samples look at together (MG_MANY at most); 0: only the one picked
    int free;          // their normals or sides differ: lights are chosen without a normal
    float3 all[MG_MANY];  // each one's weight
#endif
};

struct MgLobe
{
    PMat pm;
    float3 base, spec, coat, sheen;
    float3 n;
    float3 radius;
    float sss;
    int mode;      // MG_*
};

static const int MG_REFRACT = 1, MG_TOON = 2, MG_TOON_GLOSSY = 3, MG_TRANSLUCENT = 4;

MgLobe mg_lobe_default(MgIn s)
{
    MgLobe l = (MgLobe)0;
    l.pm.roughness = 0.5;
    l.pm.ior = 1.5;
    l.pm.spec_level = 0.5;
    l.pm.coat_ior = 1.5;
    l.pm.sheen_rough = 0.5;
    l.pm.coat_rough = 0.03;
    l.pm.tf_ior = 1.33;
    l.pm.opacity = 1.0;
    l.base = float3(0.8);
    l.spec = l.coat = l.sheen = float3(1.0);
    l.n = s.N;
    l.radius = float3(1.0);
    return l;
}

float mg_u1(int i) { return R.g_mg_u[i]; }
float2 mg_u2(int i) { return float2(R.g_mg_u[i], R.g_mg_u[i + 1]); }
float3 mg_u3(int i) { return float3(R.g_mg_u[i], R.g_mg_u[i + 1], R.g_mg_u[i + 2]); }
float4 mg_u4(int i) { return float4(R.g_mg_u[i], R.g_mg_u[i + 1], R.g_mg_u[i + 2], R.g_mg_u[i + 3]); }

// n numbers from i on, evenly spread over 0..1
float mg_table(int i, int n, float t)
{
    float x = clamp(t, 0.0, 1.0) * float(n - 1);
    int k = min(int(x), n - 2);
    return lerp(R.g_mg_u[i + k], R.g_mg_u[i + k + 1], x - float(k));
}

// where numbers that all looks share stand (matgraph.py arrays)
int mg_where(int i) { return (int(R.g_mg_u[i]) << 20) + int(R.g_mg_u[i + 1]); }
float3 mg_bytes(float x)
{
    uint n = uint(x);
    return float3(float(n & 255u), float((n >> 8) & 255u), float(n >> 16)) / 255.0;
}

// a picture's four numbers at uv (0..1, row 0 at the bottom), its pixels from i on: orrunfx.core.pictures read, ``how``: packed
float4 mg_texel(int i, int how, int2 size, int wrap, int2 p)
{
    if (wrap == 2 && (any(p < int2(0)) || any(p >= size))) return float4(0.0);
    if (wrap == 0) p = ((p % size) + size) % size;
    else if (wrap == 3)
    {
        int2 two = 2 * size;
        p = ((p % two) + two) % two;
        p = min(p, two - 1 - p);
    }
    else p = clamp(p, int2(0), size - 1);
    int k = p.y * size.x + p.x;
    if (how == 0) return mg_u4(i + 4 * k);
    float3 c = mg_bytes(R.g_mg_u[i + k]);
    if ((how & 4) != 0) c = select(c <= float3(0.04045), c / 12.92, pow((c + 0.055) / 1.055, float3(2.4)));
    return float4(c, (how & 2) != 0 ? mg_bytes(R.g_mg_u[i + size.x * size.y + k / 3])[k % 3] : 1.0);
}
float4 mg_image(int i, int how, int2 size, int wrap, int smooth, float2 uv)
{
    float2 x = clamp(uv * float2(size), float2(-1.0e9), float2(1.0e9));
    if (smooth == 0) return mg_texel(i, how, size, wrap, int2(floor(x)));
    x -= float2(0.5);
    float2 f = x - floor(x);
    int2 p = int2(floor(x));
    return lerp(lerp(mg_texel(i, how, size, wrap, p), mg_texel(i, how, size, wrap, p + int2(1, 0)), f.x),
                lerp(mg_texel(i, how, size, wrap, p + int2(0, 1)), mg_texel(i, how, size, wrap, p + int2(1, 1)), f.x), f.y);
}

// attribute ``slot`` of the mesh, ``b`` the place in the triangle
float4 mg_attr_at(MgIn s, int slot, float3 b)
{
    if (s.tri < 0) return float4(0.0);
    if (s.cp >= 0 && ((R.g_cp_i[s.cp].w >> slot) & 1) != 0) return R.g_mg_a[R.g_cp_i[s.cp].z + slot];
    int4 t = R.g_tris[s.tri];
    return R.g_mg_a[R.g_mg_v[t.x] + slot] * b.x + R.g_mg_a[R.g_mg_v[t.y] + slot] * b.y + R.g_mg_a[R.g_mg_v[t.z] + slot] * b.z;
}
float4 mg_attr(MgIn s, int slot) { return mg_attr_at(s, slot, s.bary); }

float3 mg_bary(int tri, int cp, float3 p)
{
    float3 a = tri_v(tri, 0), e1 = copy_dir(cp, tri_v(tri, 1) - a), e2 = copy_dir(cp, tri_v(tri, 2) - a), q = p - copy_v(tri, 0, cp);
    float d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2), q1 = dot(q, e1), q2 = dot(q, e2);
    float det = d11 * d22 - d12 * d12;
    if (det <= 0.0) return float3(1.0, 0.0, 0.0);
    float v = (d22 * q1 - d12 * q2) / det, w = (d11 * q2 - d12 * q1) / det;
    return float3(1.0 - v - w, v, w);
}

// the two directions slopes are taken along: the same rule as values.py's tangent()
float3 mg_t1(float3 n)
{
    float3 a = abs(n.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    return normalize(cross(a, n));
}
float4 mg_attr_step(MgIn s, int slot, int side)
{
    if (s.tri < 0) return float4(0.0);
    float3 t = mg_t1(s.N);
    if (side == 1) t = cross(s.N, t);
    return mg_attr_at(s, slot, mg_bary(s.tri, s.cp, s.P + t * s.step));
}

// how far the nearest edge of the triangle is
float mg_edge(MgIn s)
{
    if (s.tri < 0) return 1.0e30;
    float3 a = copy_dir(s.cp, tri_v(s.tri, 0)), b = copy_dir(s.cp, tri_v(s.tri, 1)), c = copy_dir(s.cp, tri_v(s.tri, 2));
    float area = length(cross(b - a, c - a));
    return min(s.bary.x * area / max(length(c - b), 1.0e-20),
               min(s.bary.y * area / max(length(c - a), 1.0e-20), s.bary.z * area / max(length(b - a), 1.0e-20)));
}

MgIn mg_in(Hit h, float3 o, float3 d, float came, MgPath path)
{
    MgIn s = (MgIn)0;
    s.m = hit_mat(h);
    s.u = R.g_mg_m[s.m].y;
    s.P = o + d * h.t;
    s.V = -d;
    s.back = dot(h.normal, d) > 0.0 ? 1.0 : 0.0;
    s.N = s.back > 0.0 ? -h.normal : h.normal;
    s.G = s.N;
    s.dist = came;
    s.step = max(came * R.g_px_angle, 1.0e-5);
    s.depth = path.depth;
    s.kind = path.kind;
    s.passed = path.passed;
    s.tri = -1;
    s.cp = -1;
    s.cd = R.g_mat_albedo[s.m].xyz;
    if (h.kind == 1)
    {
        s.tri = h.prim;
        s.cp = h.cp;
        s.bary = mg_bary(h.prim, h.cp, s.P);
        int slot = R.g_mg_m[s.m].w;
        if (slot >= 0)  // smooth normals the mesh brought
        {
            float3 a = mg_attr(s, slot).xyz;
            if (dot(a, a) > 1.0e-12)
            {
                if (h.cp >= 0)  // turned as a normal: through the cofactors of the copy's matrix
                {
                    float3 x = copy_dir(h.cp, float3(1.0, 0.0, 0.0)), y = copy_dir(h.cp, float3(0.0, 1.0, 0.0)), z = copy_dir(h.cp, float3(0.0, 0.0, 1.0));
                    a = cross(y, z) * a.x + cross(z, x) * a.y + cross(x, y) * a.z;
                }
                a = normalize(a);
                if (dot(a, s.G) < 0.0) a = -a;
                s.N = a;
            }
        }
    }
#if FEAT_GLOW
    if (h.kind == 5) s.cd = R.g_gl_c[h.prim].xyz;
#endif
    if (SCENE_FIELDS && h.kind == 3)
    {
        FieldShade fs = h.tet >= 0 ? field_shade_nm(h.prim, h.fb, h.fp, h.fn, h.normal, h.fm, h.tet) : field_shade(h.prim, h.fb, h.fp, h.fn, h.normal);
        s.cd = shade_colour(fs, s.cd);
        PMat pm = R.g_pmats[max(R.g_mat_pidx[s.m], 0)];
        s.rm = fs.ok == 1 ? shade_roughmetal(fs, pm.roughness, pm.metallic) : float2(pm.roughness, pm.metallic);
        FieldNormals fn = field_normals(h.fg, h.normal, fs, d);
        s.N = fn.n;
        s.G = fn.ng;
    }
    return s;
}

// -- rays a graph asks for ----------------------------------------------------------------------------------------------------
#if MG_RAYS
static uint g_mg_rng = 1u;

// how open the place is: the share of rays that get ``far`` without meeting anything
float mg_ao(MgIn s, int count, int inside, float3 n, float far)
{
    float3 nn = inside == 1 ? -normalize(n) : normalize(n), g = inside == 1 ? -s.G : s.G;
    float open = 0.0;
    for (int k = 0; k < count; k++)
    {
        float2 r = float2(randf(g_mg_rng), randf(g_mg_rng));
        float3 w = onb_cosine(nn, r.x, r.y);
        if (dot(w, g) <= 0.0) { open += 1.0; continue; }
        open += scene_query(s.P + g * RAY_EPS, w, 0.0, far > 0.0 ? far : 1.0e30, 1).kind == 0 ? 1.0 : 0.0;
    }
    return open / float(count);
}

// a normal that rounds edges: the mean normal of the surface within ``radius``
float3 mg_bevel(MgIn s, int count, float3 n, float radius)
{
    if (radius <= 0.0) return n;
    float3 sum = n * 1.0e-3;
    float3 t = onb_x(s.G), b = cross(s.G, t);
    for (int k = 0; k < count; k++)
    {
        // discs across three axes, as Cycles' bevel (King et al., BSSRDF importance sampling), a cubic falloff in distance
        float r0 = randf(g_mg_rng), a = 6.283185307 * randf(g_mg_rng), rr = randf(g_mg_rng);
        float3 ax = r0 < 0.5 ? s.G : (r0 < 0.75 ? t : b), u = r0 < 0.5 ? t : (r0 < 0.75 ? b : s.G), v = r0 < 0.5 ? b : (r0 < 0.75 ? s.G : t);
        float r = radius * sqrt(rr), hh = sqrt(max(radius * radius - r * r, 0.0));
        float3 o = s.P + (u * cos(a) + v * sin(a)) * r + ax * hh;
        Hit h = scene_query(o, -ax, 0.0, 2.0 * hh, 0);
        if (h.kind != 1 && h.kind != 3) continue;
        float3 p = o - ax * h.t, hn = h.normal;
        if (dot(hn, s.G) < -0.2) hn = -hn;
        float dd = length(p - s.P);
        if (dd >= radius) continue;
        float pdf = 0.5 * abs(dot(s.G, hn)) + 0.25 * (abs(dot(t, hn)) + abs(dot(b, hn)));  // of all three axes
        float x = 1.0 - dd / radius;
        sum += hn * (x * x * x / max(pdf, 1.0e-3));
    }
    return normalize(sum);
}

// where a ray from ``p`` along ``d`` meets something: the way there, or -1
float mg_ray(MgIn s, float3 p, float3 d, float far)
{
    float l = length(d);
    if (l <= 0.0) return -1.0;
    d /= l;
    if (distance(p, s.P) < RAY_EPS) p = s.P + s.G * (dot(d, s.G) >= 0.0 ? RAY_EPS : -RAY_EPS);
    Hit h = scene_query(p, d, 0.0, far > 0.0 ? far : 1.0e30, 0);
    return h.kind == 0 ? -1.0 : h.t;
}
float4 mg_ray4(MgIn s, float3 p, float3 d, float far)  // the normal there, and the way
{
    float l = length(d);
    if (l <= 0.0) return float4(0.0, 0.0, 0.0, -1.0);
    d /= l;
    if (distance(p, s.P) < RAY_EPS) p = s.P + s.G * (dot(d, s.G) >= 0.0 ? RAY_EPS : -RAY_EPS);
    Hit h = scene_query(p, d, 0.0, far > 0.0 ? far : 1.0e30, 0);
    return h.kind == 0 ? float4(0.0, 0.0, 0.0, -1.0) : float4(h.normal, h.t);
}

// what one lamp gives a surface that faces n: rgb without the surface's colour, w = 1 where nothing is in the way. The lamps
// stand at g_mg_u[first ...], 12 numbers each: place (or the way to a sun), size, colour, kind (1: a sun, 2: an area), the way it shines
// and the cosine of its half cone. Not picked by chance: a ramp over it stays clean. ``rough`` < 0: matt, else a highlight.
float4 mg_lamp(MgIn s, int first, int count, int which, int glossy, float3 n, float rough, float soft)
{
    float3 sum = float3(0.0);
    float seen = 0.0, total = 0.0;
    for (int k = 0; k < count; k++)
    {
        if (which >= 0 && k != which) continue;
        int i = first + 12 * k;
        float3 p = mg_u3(i), c = mg_u3(i + 4), w = p;
        float dist = 1.0e20, size = R.g_mg_u[i + 3] * soft;
        float kind = R.g_mg_u[i + 7];
        if (kind != 1.0)
        {
            if (size > 0.0)
            {
                float2 dk = concentric(randf(g_mg_rng), randf(g_mg_rng)) * size;
                float3 a = normalize(p - s.P);
                p += onb_x(a) * dk.x + cross(a, onb_x(a)) * dk.y;
            }
            w = p - s.P;
            dist = length(w);
            w /= max(dist, 1.0e-9);
            c /= max(dist * dist, 1.0e-12);
            float cone = R.g_mg_u[i + 11];
            if (kind == 2.0) c *= max(dot(-w, mg_u3(i + 8)), 0.0);  // an area lamp
            if (cone > -1.0) c *= smoothstep(cone, lerp(cone, 1.0, 0.15), dot(-w, mg_u3(i + 8)));
        }
        float f = max(dot(n, w), 0.0);
        if (glossy == 1)
        {
            float3 hv = normalize(w + s.V);
            float a2 = max(rough * rough * rough * rough, 1.0e-6), nh = max(dot(n, hv), 0.0), den = nh * nh * (a2 - 1.0) + 1.0;
            f = f > 0.0 ? 0.25 * a2 / (den * den) * f : 0.0;
        }
        float open = 0.0;
        if (f > 0.0 && dot(w, s.G) > 0.0)
            open = scene_query(s.P + s.G * RAY_EPS, w, 0.0, dist * (1.0 - 1.0e-4), 1).kind == 0 ? 1.0 : 0.0;
        float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
        seen += open * lum;
        total += lum;
        sum += c * f * open;
    }
    return float4(sum, total > 0.0 ? seen / total : 0.0);
}
#endif

// -- Cycles' toon lobes (closure/bsdf_toon.h, Apache-2.0): even light inside a cone, with a soft rim ------------------------
struct MgToon { float size, smooth, wide; };
MgToon mg_toon(MgLobe l)
{
    MgToon t;
    t.size = clamp(l.pm.roughness, 1.0e-5, 1.0) * 1.570796327;
    t.smooth = clamp(l.pm.coat_rough, 0.0, 1.0) * 1.570796327;
    t.wide = min(t.size + t.smooth, 1.570796327);
    return t;
}
BsdfEval mg_toon_eval(MgLobe l, float3 n, float3 v, float3 wo)
{
    BsdfEval e = {};
    float cos_o = dot(n, wo);
    if (cos_o <= 0.0) return e;
    MgToon t = mg_toon(l);
    float3 axis = l.mode == MG_TOON ? n : 2.0 * dot(n, v) * n - v;
    float ang = acos(clamp(dot(axis, wo), -1.0, 1.0));
    if (ang >= t.wide || (l.mode == MG_TOON_GLOSSY && dot(n, v) <= 0.0)) return e;
    float is = ang < t.size ? 1.0 : (t.smooth > 0.0 ? 1.0 - (ang - t.size) / t.smooth : 0.0);
    e.pdf = 0.5 * 0.3183098862 / (1.0 - cos(t.wide));
    e.f = float4(e.pdf * is);
    if (l.mode == MG_TOON) e.f_d = e.f;
    else e.f_g = e.f;
    return e;
}
BsdfSample mg_toon_sample(MgLobe l, float3 n, float3 v, float2 u)
{
    BsdfSample b = {};
    MgToon t = mg_toon(l);
    float3 axis = l.mode == MG_TOON ? n : 2.0 * dot(n, v) * n - v;
    float z = 1.0 - u.x * (1.0 - cos(t.wide)), r = sqrt(max(1.0 - z * z, 0.0)), a = 6.283185307 * u.y;
    float3 x = onb_x(axis);
    b.wo = x * (r * cos(a)) + cross(axis, x) * (r * sin(a)) + axis * z;
    BsdfEval e = mg_toon_eval(l, n, v, b.wo);
    if (e.pdf <= 0.0) return b;
    b.ok = 1;
    b.pdf = e.pdf;
    b.w = e.f / e.pdf;
    if (l.mode == MG_TOON) b.pd = float4(1.0);
    else b.pg = float4(1.0);
    return b;
}

int mg_choose(float3 w[MG_MOST], int n, float u, out float3 one)
{
    one = float3(0.0);
    float total = 0.0;
    for (int i = 0; i < n; i++) total += max(w[i].x, 0.0) + max(w[i].y, 0.0) + max(w[i].z, 0.0);
    if (!(total > 0.0)) return -1;
    float at = u * total;
    int k = -1;
    float pk = 0.0;
    for (int i = 0; i < n; i++)
    {
        float p = max(w[i].x, 0.0) + max(w[i].y, 0.0) + max(w[i].z, 0.0);
        if (p <= 0.0) continue;
        k = i;
        pk = p;
        if (at < p) break;
        at -= p;
    }
    one = max(w[k], float3(0.0)) * (total / pk);
    return k;
}

MgCover mg_cover(MgIn s, float u);              // written for the scene's graphs
void mg_lobe(MgIn s, int pick, inout MgLobe l);

bool mg_has(Hit h) { return h.kind != 0 && h.kind != 4 && R.g_mg_m[hit_mat(h)].x >= 0; }

Col mg_col(float3 c, float4 lam)
{
#if FEAT_SPEC
    float k = max(max(c.x, max(c.y, c.z)), 1.0);
    return rgb_refl4(c / k, lam) * k;
#else
    return c;
#endif
}
