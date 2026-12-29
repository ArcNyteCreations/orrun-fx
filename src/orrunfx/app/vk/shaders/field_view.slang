// SPDX-License-Identifier: GPL-3.0-or-later
// The field view on Vulkan: a field node traced from its brick store in every view mode, drawn over the store's
// box like a mesh, writing its true depth (the GL field pass, field_store.py, ported to Slang; same packed data:
// field_store.pack). Solid (and Heatmap, Color, Debug), Wire (brick-grid lines, creases, outlines on every layer),
// X-ray (every layer, see through). Lit and Rendered trace the store with the path tracer instead.

import raster;
import film;

static const int MAX_LEVELS = 8;
static const int STEPS = 256;
static const int LAYERS = 4;
static const int ES = 4096;

struct FieldView {
    int4 lev_lo[MAX_LEVELS];  // xyz: the level's lowest brick coord, w: its z offset in the index
    int4 lev_dim[MAX_LEVELS];
    int4 slots;  // xyz: atlas slots per axis, w: levels
    float4 origin;  // xyz, w: level-0 cell
    float4 lo;  // xyz: box, w: band
    float4 hi;  // xyz: box, w: lipschitz bound
    float4 line_col;  // rgb, a: edge alpha
    float pixel;  // radians per pixel (tan): the march's tolerance
    int mode;  // 0 solid, 1 wire, 2 x-ray
    int has_edges;
    float alpha;
    float grid_step;
    int ortho;  // 1: parallel rays along ortho_dir (the shadow map's view)
    float2 own;  // Lit, the object's own material: roughness (< 0: the film's) and metalness
    float4 ortho_dir;
    float4 look;  // Lit, the surface's own material: x roughness (< 0: the film's), y mottle scale (m), z amount
    float4 look2;  // rgb: the colour the mottling goes towards (display, as base)
    float4 look3;  // snow: x F0 (0: the plain material), y micro-normal depth (m), z glints per m^2, w micro scale (m)
    float4 look4;  // rgb: snow's light wrap per channel (subsurface), w: 1 when ``rest`` holds rest offsets
    int p_n;  // the paint (paint_view.py): how many stores it is in, 0 for none
    int3 p_pad;
    StructuredBuffer<float4> places;  // three rows per copy: store to world, a turn and a move (a part of an assembly)
    Texture3D<int> index;
    Texture3D<float4> rest;  // level-0 slots, 4^3 texels each: offset to the material's place at rest (MPM)
    Texture3D<float> atlas;
    Texture2D<float4> ranges;
    Texture2D<float4> recs;
    StructuredBuffer<float4> p_rows;  // 4 a store: world to store, then its origin and brick side
    StructuredBuffer<int4> p_ints;  // 3 a store: (lowest brick, first brick), (bricks, colour r, t0, rough-metal r), (t0, glow r, t0, 0)
    StructuredBuffer<uint> p_keys;
    StructuredBuffer<uint2> p_bricks;  // (the facings it has tiles for, its first tile)
    StructuredBuffer<uint> p_col;
    StructuredBuffer<uint> p_rm;
    StructuredBuffer<uint> p_emi;
};
ParameterBlock<FieldView> V;

float4 rec(int i, int k) {
    int j = 4 * i + k;
    return V.recs.Load(int3(j % ES, j / ES, 0));
}

// the sharp edge's record in cell c of a level-0 brick, or -1
int edge_find(int slot, int3 c) {
    float4 r = V.ranges.Load(int3(slot % ES, slot / ES, 0));
    int a = int(r.x), n = int(r.y);
    if (n == 0) return -1;
    int want = c.z * 64 + c.y * 8 + c.x, b = a + n;
    while (a < b) {
        int m = (a + b) / 2;
        if (int(rec(m, 3).x) < want) a = m + 1; else b = m;
    }
    if (a >= int(r.x) + n) return -1;
    return int(rec(a, 3).x) == want ? a : -1;
}

// Which of a record's planes is the surface where they read dk. off: of a saddle's planes 1 and 2, the one that meets
// plane 0 nowhere here (-1: no saddle).
int plane_on(float dk[3], int cnt, int how, out int off) {
    bool use_min = (how & 1) != 0;
    int on = 0;
    off = -1;
    if ((how & 2) != 0) {  // plane 0 against the other two, which combine the other way
        int in_ = (use_min ? dk[2] > dk[1] : dk[2] < dk[1]) ? 2 : 1;
        off = 3 - in_;
        return (use_min ? dk[in_] < dk[0] : dk[in_] > dk[0]) ? in_ : 0;
    }
    for (int k = 1; k < cnt; ++k)
        if (use_min ? dk[k] < dk[on] : dk[k] > dk[on]) on = k;
    return on;
}

float edge_dist(int slot, int3 c, float3 rel, out float gap) {
    gap = 1e30;
    if (V.has_edges == 0) return 1e30;
    int a = edge_find(slot, c);
    if (a < 0) return 1e30;
    float4 h = rec(a, 3);
    int cnt = int(h.y), how = int(h.z + 0.5);
    float dk[3];
    float3 nk[3];
    for (int k = 0; k < 3; ++k) {
        float4 p = rec(a, k);
        nk[k] = p.xyz;
        dk[k] = dot(p.xyz, rel) - p.w;
    }
    int off, on = plane_on(dk, cnt, how, off);
    float d = dk[on];
    for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 3; ++j)
            if (j < cnt && (i == on || j == on) && !(i == 0 && j == off)) gap = min(gap, abs(dk[i] - dk[j]) / max(length(nk[i] - nk[j]), 1e-3));
    return d;
}

float atlas_at(int3 i) { return V.atlas.Load(int4(i, 0)); }

float sdf_at(float3 p, out float gap, bool exact) {
    gap = 1e30;
    int nlev = V.slots.w;
    float cell0 = V.origin.w, band = V.lo.w;
    for (int l = 0; l < nlev; ++l) {
        float c = cell0 * float(1 << l);
        float3 g = (p - V.origin.xyz) / c;
        int3 llo = V.lev_lo[l].xyz, ldim = V.lev_dim[l].xyz;
        if (l == nlev - 1)
            g = clamp(g, float3(llo * 8), float3((llo + ldim) * 8) - 1e-3);
        int3 b = int3(floor(g / 8.0));
        int3 ib = b - llo;
        if (any(ib < int3(0)) || any(ib >= ldim)) continue;
        int slot = V.index.Load(int4(ib + int3(0, 0, V.lev_lo[l].w), 0));
        if (slot < 0) continue;
        float3 local = clamp(g - float3(b) * 8.0, 0.0, 8.0);
        int3 s = int3(slot % V.slots.x, (slot / V.slots.x) % V.slots.y, slot / (V.slots.x * V.slots.y));
        float q;
        if (exact) {
            int3 i0 = min(int3(floor(local)), int3(7)) + s * 9;
            float3 f = local - float3(i0 - s * 9);
            float4 z0 = float4(atlas_at(i0), atlas_at(i0 + int3(1, 0, 0)), atlas_at(i0 + int3(0, 1, 0)),
                               atlas_at(i0 + int3(1, 1, 0)));
            float4 z1 = float4(atlas_at(i0 + int3(0, 0, 1)), atlas_at(i0 + int3(1, 0, 1)),
                               atlas_at(i0 + int3(0, 1, 1)), atlas_at(i0 + int3(1, 1, 1)));
            float4 z = lerp(z0, z1, f.z);
            float2 y = lerp(z.xz, z.yw, f.x);
            q = lerp(y.x, y.y, f.y);
        } else {
            uint w, h, dd;
            V.atlas.GetDimensions(w, h, dd);
            q = V.atlas.SampleLevel(F.lin, (float3(s) * 9.0 + local + 0.5) / float3(w, h, dd), 0.0);
        }
        float d = (q * 2.0 - 1.0) * band * c;
        if (l == 0 && V.has_edges != 0) {
            int3 ci = clamp(int3(floor(local)), int3(0), int3(7));
            float e = edge_dist(slot, ci, p - (V.origin.xyz + (float3(b * 8 + ci) + 0.5) * c), gap);
            if (e < 1e29) d = e;
        }
        return d;
    }
    return band * cell0 * float(1 << (nlev - 1));
}
float sdf(float3 p) { float g; return sdf_at(p, g, false); }
float sdf_exact(float3 p) { float g; return sdf_at(p, g, true); }

float3 normal_at(float3 x, float e) {
    return normalize(float3(1, -1, -1) * sdf_exact(x + e * float3(1, -1, -1))
                   + float3(-1, -1, 1) * sdf_exact(x + e * float3(-1, -1, 1))
                   + float3(-1, 1, -1) * sdf_exact(x + e * float3(-1, 1, -1))
                   + float3(1, 1, 1) * sdf_exact(x + e * float3(1, 1, 1)));
}

// The stored distances are 8 bits, so a normal read over half a cell has a grain of a few degrees. Where the surface is
// smooth it is read over a cell and a half. The mean of those four reads is 0 on a plane and grows as soon as one of
// them passes a crease or the surface bends: there the short read stays, so edges keep their width. Beside a cut's corner
// the four can cancel out by chance along a thin curve, so where the two normals differ each is read to the other side too.
float3 smooth_normal(float3 x, float e) {
    float3 N = normal_at(x, e), W = float3(0.0);
    float w = 3.0 * e, sum = 0.0;
    float a[4];
    const float3 dir[4] = { float3(1, -1, -1), float3(-1, -1, 1), float3(-1, 1, -1), float3(1, 1, 1) };
    for (int k = 0; k < 4; ++k) {
        a[k] = sdf_exact(x + w * dir[k]);
        sum += a[k];
        W += a[k] * dir[k];
    }
    float bend = abs(sum) / (4.0 * w);
    if (bend > 0.007) {
        // a thin sheet: that wide read comes out on its other side, so read as wide along the surface only
        float3 T = normalize(abs(N.z) < 0.7 ? float3(-N.y, N.x, 0.0) : float3(0.0, -N.z, N.y)), B = cross(N, T);
        float t0 = sdf_exact(x - w * T), t1 = sdf_exact(x + w * T), b0 = sdf_exact(x - w * B), b1 = sdf_exact(x + w * B);
        float3 S = normalize(N + (T * (t1 - t0) + B * (b1 - b0)) / (2.0 * w));
        float over = max(abs(t0 + t1), abs(b0 + b1)) / (2.0 * w);
        N = normalize(lerp(S, N, smoothstep(0.007, 0.025, over)));
    }
    if (bend > 0.025) return N;
    W = normalize(W);
    if (dot(W, N) < 0.998)
        for (int k = 0; k < 4; ++k) bend = max(bend, 0.25 * abs(a[k] + sdf_exact(x - w * dir[k])) / w);
    return normalize(lerp(W, N, smoothstep(0.007, 0.025, bend)));
}

// The record of the sharp edge in the level-0 cell that holds p, or -1.
int edge_record(float3 p, out float3 centre) {
    float c = V.origin.w;
    float3 g = (p - V.origin.xyz) / c;
    int3 b = int3(floor(g / 8.0));
    int3 ib = b - V.lev_lo[0].xyz;
    centre = float3(0.0);
    if (any(ib < int3(0)) || any(ib >= V.lev_dim[0].xyz)) return -1;
    int slot = V.index.Load(int4(ib + int3(0, 0, V.lev_lo[0].w), 0));
    if (slot < 0) return -1;
    int3 ci = clamp(int3(floor(g - float3(b) * 8.0)), int3(0), int3(7));
    centre = V.origin.xyz + (float3(b * 8 + ci) + 0.5) * c;
    return edge_find(slot, ci);
}

// Beside a sharp edge the reads above reach over it and round its shading off by a cell to each side, which on a narrow
// bevel is all of it. The edge's cells know the true planes that meet there: x takes the plane it lies on, mixed over the
// eight cells round it (so a face that curves away from its edge stays smooth), and with the plane across the edge over
// one pixel (px) only, and only where that plane is seen too (Vv: towards the eye): a face turned away drew a dark
// line along the edge that hides it. Solid passes px 0: its edge pixels are the mean of several rays instead (field_fs), as a
// normal between two faces can catch more light than either (bright dashes).
float3 crease_normal(float3 x, float3 N, float px, float3 Vv) {
    if (V.has_edges == 0) return N;
    float cell = V.origin.w, most = 0.0;
    int a[8];
    float w[8];
    float3 at[8];
    int first = -1;
    float3 f = frac((x - V.origin.xyz) / cell - 0.5);
    for (int i = 0; i < 8; ++i) {
        float3 s = float3(float(i & 1), float((i >> 1) & 1), float(i >> 2));
        float3 t = lerp(1.0 - f, f, s);
        w[i] = t.x * t.y * t.z;
        a[i] = edge_record(x + (s - f) * cell, at[i]);
        if (a[i] >= 0 && w[i] > most) { most = w[i]; first = i; }
    }
    if (first < 0) return N;
    float best = 0.25 * cell, other = 1e30, reach = 1e30;
    float3 M = N, O = N;
    float4 h = rec(a[first], 3);
    int mine = -1, cnt = int(h.y), how = int(h.z + 0.5), off;
    float dk[3];
    for (int k = 0; k < 3; ++k) {
        float4 p = rec(a[first], k);
        dk[k] = dot(p.xyz, x - at[first]) - p.w;
    }
    int on = plane_on(dk, cnt, how, off);
    for (int k = 0; k < cnt; ++k) {
        float3 n = rec(a[first], k).xyz;
        // right at a corner N mixes the faces: there the one that is the surface counts, if it can be seen
        bool fits = dot(n, N) > 0.3 || (k == on && abs(dk[k]) < 0.02 * cell && dot(n, Vv) > 0.0);
        if (abs(dk[k]) < best && fits) { best = abs(dk[k]); M = n; mine = k; }
    }
    if (mine < 0) return N;
    if (mine != 0) off = -1;  // on a saddle's plane 0 the line of the one that ends at the corner goes no further
    float3 in_ = abs(x - at[first]);
    bool own = max(in_.x, max(in_.y, in_.z)) <= 0.501 * cell;  // a neighbour's edge doesn't run through this cell
    for (int k = 0; k < cnt; ++k) {
        float4 p = rec(a[first], k);
        float d = abs(dot(p.xyz, x - at[first]) - p.w) / max(length(p.xyz - M), 1e-3);
        if (k == mine || k == off) continue;
        reach = min(reach, d);
        if (own && d < other && dot(p.xyz, Vv) > 0.0) { other = d; O = p.xyz; }
    }
    float3 sum = float3(0.0);
    float total = 0.0;
    for (int i = 0; i < 8; ++i) {
        if (a[i] < 0) continue;
        float like = 0.8;
        float3 n = float3(0.0);
        int c = int(rec(a[i], 3).y);
        for (int k = 0; k < c; ++k) {
            float3 q = rec(a[i], k).xyz;
            if (dot(q, M) > like) { like = dot(q, M); n = q; }
        }
        if (like > 0.8) { sum += w[i] * n; total += w[i]; }
    }
    // where few cells round x hold a record the wide read N fills in, but not where it reaches over the edge itself
    float3 far_ = normalize(lerp(M, N, smoothstep(cell, 2.0 * cell, reach)));
    float3 S = normalize(lerp(far_, sum / max(total, 1e-6), saturate(2.0 * total)));
    return px > 0.0 ? normalize(lerp(O, S, 0.5 + 0.5 * smoothstep(0.0, px, other))) : S;
}

// The normal of a surface seen along -Vv. At an outline it is averaged with the hidden side's and can point a little
// away: it is laid level with the view, not turned round (that lit single pixels along outlines from behind).
float3 facing(float3 N, float3 Vv) {
    float c = dot(N, Vv);
    if (c < -0.7) return -N;  // the inside of an open surface
    return c < 0.0 ? normalize(N - 1.02 * c * Vv) : N;
}

float2 slab(float3 o, float3 d) {
    float3 inv = 1.0 / d, a = (V.lo.xyz - o) * inv, b = (V.hi.xyz - o) * inv;
    float3 n = min(a, b), f = max(a, b);
    return float2(max(max(n.x, n.y), max(n.z, 0.0)), min(f.x, min(f.y, f.z)));
}

// The first crossing past t, or -1. closest: how near the ray came to the surface, in pixels, at tclose. skim: how near it
// passed something in front before it went on, an edge that covers part of the pixel.
float crossing(float3 o, float3 d, float t, float far, inout int steps, out float closest, out float tclose, out float skim) {
    closest = 1e9;
    skim = 1e9;
    tclose = t;
    float last = 1e9, hit = -1.0;  // (one way out of the loop: the shader compiler lost rays with returns in it)
    bool nearing = false;
    float lip = V.hi.w;
    float fp = sdf(o + t * d);
    int cap = lip > 1.05 ? 4 * STEPS : STEPS;  // steep fields take shorter steps, so they get more of them
    while (steps < cap) {
        steps += 1;
        float tol = V.pixel * (V.ortho != 0 ? 1.0 : max(t, 1e-3));
        float af = abs(fp);
        if (af / tol < closest) { closest = af / tol; tclose = t; }
        if (af / tol > last && nearing) skim = min(skim, last);
        nearing = af / tol < last;
        last = af / tol;
        // A slope bound over 1 comes from a few steep cells; dividing every step by it would use the steps up before a
        // ray gets past a surface it only skims (a hole). Half a cell is always safe: no sheet in the bricks is thinner.
        float tn = t + max(max(0.9 * af / lip, min(0.9 * af, 0.5 * V.origin.w)), 0.5 * tol);
        if (tn > far) break;
        float f = sdf(o + tn * d);
        if ((f < 0.0) != (fp < 0.0)) {
            float a = t, b = tn;
            for (int k = 0; k < 14; ++k) {
                float m = 0.5 * (a + b), fm = sdf_exact(o + m * d);
                if ((fm < 0.0) == (fp < 0.0)) a = m; else b = m;
            }
            hit = 0.5 * (a + b);
            break;
        }
        t = tn;
        fp = f;
    }
    return hit;
}

// --- paint: the surface tiles of the field's own stores (paint_view.py ``read`` is the same on the processor) ----------
struct Paint {
    bool ok;
    float3 colour;  // sRGB, as display colours are
    float rough;  // < 0: none
    float metal;
    float3 glow;  // linear
};

// The tile of facing f in brick b (from the store's lowest) of store i, or -1
int paint_tile(int i, int3 b, int f) {
    if (any(b < int3(0)) || any(b > int3(1023))) return -1;
    uint k = uint(b.x) << 20 | uint(b.y) << 10 | uint(b.z);
    int a = V.p_ints[3 * i].w, z = a + V.p_ints[3 * i + 1].x, top = z;
    [loop] while (a < z) {
        int m = (a + z) / 2;
        if (V.p_keys[m] < k) a = m + 1; else z = m;
    }
    if (a >= top || V.p_keys[a] != k) return -1;
    uint2 r = V.p_bricks[a];
    if (((r.x >> uint(f)) & 1u) == 0u) return -1;
    return int(r.y) + int(countbits(r.x & ((1u << uint(f)) - 1u)));
}

float3 paint_texel(int what, int i) {
    uint v = what == 0 ? V.p_col[i] : what == 1 ? V.p_rm[i] : V.p_emi[i];
    float3 c = float3(float(v & 255u), float((v >> 8) & 255u), float((v >> 16) & 255u)) / 255.0;
    return what == 2 ? c * exp2(float(v >> 24) - 128.0) : c;
}

float3 paint_bilinear(int what, int r, int t0, float2 uv) {
    float2 q = clamp(uv * float(r) - 0.5, 0.0, float(r) - 1.0);
    int2 q0 = min(int2(q), int2(r - 2));
    float2 w = q - float2(q0);
    int j = t0 + q0.y * r + q0.x;
    return lerp(lerp(paint_texel(what, j), paint_texel(what, j + 1), w.x),
                lerp(paint_texel(what, j + r), paint_texel(what, j + r + 1), w.x), w.y);
}

Paint paint_at(float3 x, float3 n) {
    Paint p;
    p.ok = false;
    p.colour = float3(0.0);
    p.rough = -1.0;
    p.metal = 0.0;
    p.glow = float3(0.0);
    // first the bricks the point is in, then the ones round them: the view's surface can lie a little off the store's
    [loop] for (int reach = 0; reach < 2; ++reach) {
        [loop] for (int i = 0; i < V.p_n; ++i) {
            float4 at = V.p_rows[4 * i + 3];
            float3 l = float3(dot(V.p_rows[4 * i], float4(x, 1.0)), dot(V.p_rows[4 * i + 1], float4(x, 1.0)),
                              dot(V.p_rows[4 * i + 2], float4(x, 1.0)));
            float3 nl = float3(dot(V.p_rows[4 * i].xyz, n), dot(V.p_rows[4 * i + 1].xyz, n), dot(V.p_rows[4 * i + 2].xyz, n));
            float3 g = (l - at.xyz) / at.w, fl = floor(g), loc = g - fl, an = abs(nl);
            int3 b = int3(fl) - V.p_ints[3 * i].xyz;
            int a0 = an.x >= an.y ? (an.x >= an.z ? 0 : 2) : (an.y >= an.z ? 1 : 2);
            int u = (a0 + 1) % 3, v = (a0 + 2) % 3;
            int a1 = an[u] >= an[v] ? u : v;
            [loop] for (int side = 0; side < 2; ++side) {
                int a = side == 0 ? a0 : a1;
                int f = 2 * a + (nl[a] < 0.0 ? 1 : 0), t = -1;
                float3 where = loc;
                float best = 1e30;
                [loop] for (int k = 0; k < (reach == 0 ? 1 : 27); ++k) {
                    int3 o = reach == 0 ? int3(0) : int3(k / 9, (k / 3) % 3, k % 3) - 1;
                    float3 m = loc - float3(o), out_ = max(-m, 0.0) + max(m - 1.0, 0.0);
                    float gap = dot(out_, out_);
                    if (gap >= best) continue;
                    int tk = paint_tile(i, b + o, f);
                    if (tk >= 0) { t = tk; best = gap; where = m; }
                }
                if (t < 0) continue;
                float2 uv = saturate(a == 0 ? where.yz : a == 1 ? where.xz : where.xy);
                int4 i1 = V.p_ints[3 * i + 1], i2 = V.p_ints[3 * i + 2];
                p.ok = true;
                p.colour = paint_bilinear(0, i1.y, i1.z + t * i1.y * i1.y, uv);
                if (i1.w > 0) {
                    float3 rm = paint_bilinear(1, i1.w, i2.x + t * i1.w * i1.w, uv);
                    p.rough = rm.x;
                    p.metal = rm.y;
                }
                if (i2.y > 0) p.glow = paint_bilinear(2, i2.y, i2.z + t * i2.y * i2.y, uv);
                return p;
            }
        }
    }
    return p;
}

// value noise in 0..1 (trilinear over a hashed lattice): the MPM looks' mottling
float lattice(int3 c) {
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float(h & 0xFFFFu) / 65535.0;
}
float vnoise(float3 p) {
    float3 f = floor(p), u = p - f;
    u = u * u * (3.0 - 2.0 * u);
    int3 c = int3(f);
    float a = lerp(lerp(lattice(c), lattice(c + int3(1, 0, 0)), u.x),
                   lerp(lattice(c + int3(0, 1, 0)), lattice(c + int3(1, 1, 0)), u.x), u.y);
    float b = lerp(lerp(lattice(c + int3(0, 0, 1)), lattice(c + int3(1, 0, 1)), u.x),
                   lerp(lattice(c + int3(0, 1, 1)), lattice(c + int3(1, 1, 1)), u.x), u.y);
    return lerp(a, b, u.z);
}

// where the material at x was at rest (MPM: x + the store's rest offset, trilinear in its level-0 brick; x where
// there is none), so the Lit textures move with the material and never slide through it
float3 rest_at(float3 x) {
    if (V.look4.w < 0.5) return x;
    float c = V.origin.w;
    float3 g = (x - V.origin.xyz) / c;
    int3 llo = V.lev_lo[0].xyz, ldim = V.lev_dim[0].xyz;
    int3 b = int3(floor(g / 8.0));
    int3 ib = b - llo;
    if (any(ib < int3(0)) || any(ib >= ldim)) return x;
    int slot = V.index.Load(int4(ib + int3(0, 0, V.lev_lo[0].w), 0));
    if (slot < 0) return x;
    int3 s = int3(slot % V.slots.x, (slot / V.slots.x) % V.slots.y, slot / (V.slots.x * V.slots.y));
    // 4 samples a side, at block centres; past the outer ones (the half sample next to each brick face) the
    // edge pair is extended linearly, so both bricks reach the same value at their shared face (no seams)
    float3 q = (g - float3(b) * 8.0) / 2.0 - 0.5;
    int3 i0 = clamp(int3(floor(q)), int3(0), int3(2));
    float3 f = q - float3(i0);
    int3 o = s * 4 + i0;
    float3 r = lerp(lerp(lerp(V.rest.Load(int4(o, 0)).xyz, V.rest.Load(int4(o + int3(1, 0, 0), 0)).xyz, f.x),
                         lerp(V.rest.Load(int4(o + int3(0, 1, 0), 0)).xyz, V.rest.Load(int4(o + int3(1, 1, 0), 0)).xyz, f.x), f.y),
                    lerp(lerp(V.rest.Load(int4(o + int3(0, 0, 1), 0)).xyz, V.rest.Load(int4(o + int3(1, 0, 1), 0)).xyz, f.x),
                         lerp(V.rest.Load(int4(o + int3(0, 1, 1), 0)).xyz, V.rest.Load(int4(o + int3(1, 1, 1), 0)).xyz, f.x), f.y),
                    f.z);
    return x + r;
}

uint hash3(int3 c, uint salt) {
    uint h = uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ uint(c.z) * 83492791u ^ salt * 2654435761u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    return h ^ (h >> 16);
}

// glints (Sola's rule 1, after Zirr & Kaplanyan 2016 / Deliot & Belcour 2023's counting): crystal facets lie
// ``rate`` per m^2 of the rest surface; a pixel sees a cell of its own size there (rest space, a power of two:
// the facets move with the snow, stand still for a still camera) holding k of them, k Poisson with mean lambda.
// Returns k / lambda (mean 1, so the lobe's energy is only handed out unevenly), blended over two cell sizes.
float spark_at(float3 X, float foot, float rate, uint salt = 0u, float cell_mean = 0.0) {
    if (rate <= 0.0 && cell_mean <= 0.0) return 1.0;
    float lf = log2(max(foot, 1e-6));
    float l0 = floor(lf), fr = lf - l0;
    float out = 0.0;
    for (int j = 0; j < 2; ++j) {
        float size = exp2(l0 + 2.0 + float(j));  // (cells of 4 pixels: a glint survives supersampling and JPEG)
        float lam = cell_mean > 0.0 ? cell_mean : rate * size * size;  // (cell_mean: a count per cell given)
        uint h = hash3(int3(floor(X / size)), uint(int(l0) + j + 64) ^ salt);
        float u = float(h & 0xFFFFFFu) / 16777216.0;
        float k;
        if (lam > 8.0) {  // many: about normal
            float u2 = float(hash3(int3(floor(X / size)), uint(int(l0) + j + 977) ^ salt) & 0xFFFFFFu) / 16777216.0;
            k = max(lam + sqrt(lam) * sqrt(-2.0 * log(max(u, 1e-6))) * cos(6.2831853 * u2), 0.0);
        } else {  // Poisson by its CDF
            float p = exp(-lam), c = p;
            k = 0.0;
            while (u > c && k < 32.0) { k += 1.0; p *= lam / k; c += p; }
        }
        out += (j == 0 ? 1.0 - fr : fr) * k / lam;
    }
    return out;
}

// Glints, one ice facet per cell (snow look round 6: counting facets on the smooth lobe lit whole crests at once,
// shards up to 65 px). A pixel-sized cell (4 pixels, rest space, two sizes blended) holds a facet with chance q =
// GLINT_CELLS * rate / 10^4; its normal is drawn from the snow's own GGX lobe round N with the cell's hash, and it
// flashes when that normal lies within GLINT_COS of H (the sun's disc blurred by the crystal's own unevenness), as
// a dot of one to two pixels (one was averaged away by the jittered samples) round a hashed point of the cell. The chance of a flash is q * D(H) (N.H) * solid angle,
// so a flash returns 1 over it: the lobe's energy on average (less the dot's share of its cell), handed out as
// rare points, independent from cell to cell. shade_snow scales them by GLINT_GAIN and caps them. ``rate``: the
// material's glints per m^2 / 10^4 scale (20000 packed: a facet in half the cells).
static const float GLINT_CELLS = 0.25;
static const float GLINT_COS = 0.985;  // 10 degrees (5 left 7 dots per 100k px, dust not sparkle: round 7)
float spark_lobe(float3 X, float foot, float rate, float3 N, float3 H, float rough, float3 Ng) {
    if (rate <= 0.0) return 1.0;
    float a = max(rough * rough, 1e-3), a2 = a * a, NH = max(dot(N, H), 0.0);
    float D = a2 / (3.14159265 * pow(NH * NH * (a2 - 1.0) + 1.0, 2.0));
    float q = clamp(GLINT_CELLS * rate * 1e-4, 1e-4, 1.0);
    float P = clamp(D * NH * 6.2831853 * (1.0 - GLINT_COS), 1e-6, 1.0);
    float3 T = normalize(cross(N, abs(N.z) < 0.9 ? float3(0, 0, 1) : float3(1, 0, 0)));
    float3 B = cross(N, T);
    float lf = log2(max(foot, 1e-6));
    float l0 = floor(lf), fr = lf - l0;
    float out = 0.0;
    for (int j = 0; j < 2; ++j) {
        float size = exp2(l0 + 2.0 + float(j));
        int3 c = int3(floor(X / size));
        uint salt = uint(int(l0) + j + 64);
        float u1 = float(hash3(c, salt) & 0xFFFFFFu) / 16777216.0;
        if (u1 >= q) continue;
        float u2 = float(hash3(c, salt + 977u) & 0xFFFFFFu) / 16777216.0;
        float u3 = float(hash3(c, salt + 1931u) & 0xFFFFFFu) / 16777216.0;
        float th = atan(a * sqrt(u2 / max(1.0 - u2, 1e-6))), ph = 6.2831853 * u3;
        float3 m = sin(th) * (cos(ph) * T + sin(ph) * B) + cos(th) * N;
        if (dot(m, H) < GLINT_COS) continue;
        uint hc = hash3(c, salt + 3089u);
        float3 at = (float3(c) + 0.25 + 0.5 * float3(float(hc & 1023u), float((hc >> 10) & 1023u),
                                                    float((hc >> 20) & 1023u)) / 1024.0) * size;
        float3 d = X - at;
        float r = length(d - Ng * dot(d, Ng));  // across the surface (the true one: round the micro-relief
        // normal, deep grain tilted the dot into slivers up to 30 px, round 8)
        out += (j == 0 ? 1.0 - fr : fr) * (1.0 - smoothstep(0.75 * foot, 1.5 * foot, r)) / (q * P);
    }
    return out;
}

// micro relief of the material at rest (four octaves an octave apart, faded by the pixel's footprint so it never shimmers): the
// normal tilted by the gradient of a height ``depth`` deep at ``scale``, two thirds of it at half the size, and so on
float3 micro_normal(float3 N, float3 X, float depth, float scale, float foot) {
    if (depth <= 0.0) return N;
    float3 g = float3(0.0);
    float s = scale, d = depth;
    for (int o = 0; o < 4; ++o, s *= 0.5, d *= 0.67) {  // (each octave keeps a third of the slope: round 8)
        float w = smoothstep(2.0 * foot, 4.0 * foot, s);
        if (w <= 0.0) break;
        float e = 0.25 * s;
        float h0 = vnoise(X / s);
        g += w * d / e * float3(vnoise((X + float3(e, 0, 0)) / s) - h0, vnoise((X + float3(0, e, 0)) / s) - h0,
                                vnoise((X + float3(0, 0, e)) / s) - h0);
    }
    return normalize(N - (g - dot(g, N) * N));
}

float wire_lines(float3 x, float3 N, float3 d, float t) {
    float w = V.pixel * (V.ortho != 0 ? 1.0 : max(t, 1e-3));
    float gap;
    sdf_at(x, gap, false);
    float l = 1.0 - smoothstep(0.6 * w, 1.4 * w, gap);
    float sil = 1.0 - smoothstep(0.12, 0.28, abs(dot(N, d)));
    l = max(l, sil);
    float sp = V.grid_step;
    float3 g = (x - V.origin.xyz) / sp;
    for (int a = 0; a < 3; ++a) {
        if (abs(N[a]) > 0.92) continue;
        float dist = abs(frac(g[a] + 0.5) - 0.5) * sp / max(sqrt(1.0 - N[a] * N[a]), 0.2);
        l = max(l, 0.55 * (1.0 - smoothstep(0.5 * w, 1.1 * w, dist)));
    }
    return l;
}

// The march runs in the store's own place; what the view and the light read is in the world.
static float3x4 place;  // of the copy being drawn, set first by both stages
void stand(uint copy) { place = float3x4(V.places[3 * copy], V.places[3 * copy + 1], V.places[3 * copy + 2]); }
float3 to_world(float3 x) { return mul(place, float4(x, 1.0)); }
float3 turn_world(float3 v) { return mul((float3x3)place, v); }
float3 turn_store(float3 v) { return mul(v, (float3x3)place); }
float3 to_store(float3 x) { return turn_store(x - float3(place[0].w, place[1].w, place[2].w)); }

struct BoxOut { float4 pos : SV_Position; float3 wpos : TEXCOORD0; nointerpolation uint copy : TEXCOORD1; };

[shader("vertex")]
BoxOut box_vs(uint vid : SV_VertexID, uint copy : SV_InstanceID) {
    stand(copy);
    // the box's 36 corners from the vertex id: face f = vid / 6 (axis f / 2, side f % 2)
    uint f = vid / 6, c = vid % 6;
    const float2 q[6] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1) };
    uint axis = f / 2;
    float side = (f % 2) == 0 ? -1.0 : 1.0;
    float3 p = float3(0.0);
    p[axis] = side;
    p[(axis + 1) % 3] = q[c].x * side;
    p[(axis + 2) % 3] = q[c].y;
    BoxOut o;
    o.copy = copy;
    o.wpos = to_world(lerp(V.lo.xyz, V.hi.xyz, p * 0.5 + 0.5));
    o.pos = mul(F.view_proj, float4(o.wpos, 1.0));
    return o;
}

float depth_of(float3 x) {
    float4 clip = mul(F.view_proj, float4(to_world(x), 1.0));
    return clamp(clip.z / clip.w, 0.0, 1.0);
}

// Solid's colour where a ray along d meets the surface: the paint there under the view's light.
float3 solid_colour(float3 x, float3 d, float t, float3 base) {
    float3 N = facing(crease_normal(x, smooth_normal(x, max(0.5 * V.origin.w, 0.5 * V.pixel * t)), 0.0, -d), -d);
    if (V.p_n > 0) {
        Paint p = paint_at(x, N);
        if (p.ok) base = p.colour;
    }
    N = turn_world(N);
    if (F.lighting != 0) return solid_other(F.lighting, view_normal(N), base);
    return studio(base, N, turn_world(-d), normalize(F.light.xyz));
}

[shader("fragment")]
DepthTargets field_fs(BoxOut i) {
    stand(i.copy);
    DepthTargets t;
    float3 o = F.eye.xyz, d = normalize(i.wpos - F.eye.xyz);
    if (F.eye.w > 0.0) {
        d = -F.view[2].xyz;
        o = i.wpos - d * dot(i.wpos - o, d);
    }
    if (V.ortho != 0) {
        d = normalize(V.ortho_dir.xyz);
        o = i.wpos - d * dot(V.hi.xyz - V.lo.xyz, float3(1.0)) * 2.0;
    }
    o = to_store(o);
    d = turn_store(d);
    float2 span = slab(o, d);
    if (span.y <= span.x) discard;
    int steps = 0;
    float closest, tclose;
    float t0 = span.x;
    float3 base = D.base.rgb;
    int mode = V.mode;
    float cell0 = V.origin.w;
    if (sdf(o + t0 * d) < 0.0 && mode != 1 && mode != 2) {
        t.depth = depth_of(o + t0 * d);
        if (mode == 4) return t;
        t.normal = float4(0.0, 0.0, 1.0, 1.0);
        t.color = float4(base * 0.35, 1.0);
        return t;
    }
    float skim;
    float tt = crossing(o, d, t0, span.y, steps, closest, tclose, skim);
    float3 N0 = float3(0.0);  // the normal at the hit, where the test for edges has read it
    if (mode == 0) {  // Solid: a pixel an edge runs through is the mean of eight rays, each lit by the face it meets
        bool edge = tt < 0.0 ? closest < 0.75 : skim < 1.0;
        if (tt >= 0.0 && !edge) {
            float gap;
            float3 x = o + tt * d;
            sdf_at(x, gap, false);
            edge = gap < V.pixel * (V.ortho != 0 ? 1.0 : tt);
            if (!edge) {
                N0 = smooth_normal(x, max(0.5 * cell0, 0.5 * V.pixel * tt));
                edge = abs(dot(N0, d)) < 0.2;
            }
        }
        if (edge) {
            const float2 at[8] = { float2(1, -3), float2(-1, 3), float2(5, 1), float2(-3, -5), float2(-5, 5), float2(-7, -1),
                                   float2(3, 7), float2(7, -7) };
            float4 sum = float4(0.0);
            float front = 1e30;
            float wide = V.pixel * (V.ortho != 0 || F.eye.w > 0.0 ? 1.0 : dot(turn_world(d), -F.view[2].xyz));  // a pixel, one unit along d
            for (int k = 0; k < 8; ++k) {
                float3 aside = wide / 16.0 * turn_store(at[k].x * F.view[0].xyz + at[k].y * F.view[1].xyz), ok = o, dk = d;
                if (V.ortho != 0 || F.eye.w > 0.0) ok += aside;
                else dk = normalize(d + aside);
                float2 sk = slab(ok, dk);
                int n = 0;
                float a, b, c, tk = -1.0;
                if (sk.y > sk.x) tk = crossing(ok, dk, sk.x, sk.y, n, a, b, c);
                if (tk >= 0.0) {
                    float3 xk = ok + tk * dk;
                    sum += float4(solid_colour(xk, dk, tk, base), 1.0);
                    if (tk < front) { front = tk; t.depth = depth_of(xk); }
                }
            }
            if (sum.w == 0.0) discard;
            float3 x = o + (tt < 0.0 ? tclose : tt) * d;
            t.color = float4(sum.rgb / sum.w, sum.w / 8.0);
            t.normal = float4(view_normal(turn_world(facing(crease_normal(x, smooth_normal(x, max(0.5 * cell0, 0.5 * V.pixel * front)), 0.0, -d), -d))),
                              sum.w > 7.5 ? 1.0 : 0.0);
            if (tt >= 0.0) t.depth = depth_of(x);
            return t;
        }
    }
    float cover = 1.0;
    if (tt < 0.0) {
        if (closest > 0.75 || mode == 4) discard;
        float3 xc = o + tclose * d;
        float3 Nc = normal_at(xc, max(0.5 * cell0, 0.5 * V.pixel * tclose));
        if (abs(dot(Nc, d)) > 0.45) discard;
        float tolc = V.pixel * max(tclose, 1e-3);
        if (sdf(xc - Nc * (abs(sdf(xc)) + max(tolc, 0.25 * cell0))) >= 0.0) discard;
        cover = clamp(0.75 - closest, 0.0, 1.0);
        if (cover <= 0.0) discard;
        tt = tclose;
    }
    float3 x = o + tt * d;
    t.depth = depth_of(x);
    if (mode == 4) return t;
    float e = max(0.5 * cell0, 0.5 * V.pixel * tt);
    float3 N = crease_normal(x, any(N0 != 0.0) ? N0 : smooth_normal(x, e), mode == 0 ? 0.0 : V.pixel * tt, -d);
    float3 Vv = -d;
    N = facing(N, Vv);
    float3 Nv = view_normal(turn_world(N));
    t.normal = float4(Nv, cover > 0.99 ? 1.0 : 0.0);
    if (mode == 1 || mode == 2) {
        float3 acc = float3(0.0);
        float acc_a = 0.0;
        float3 L0 = turn_store(normalize(F.light.xyz));
        for (int layer = 0; layer < LAYERS; ++layer) {
            float l = wire_lines(x, N, d, tt);
            float shade = 0.55 + 0.45 * abs(dot(N, L0));
            float3 c = mode == 2 ? lerp(base * shade, V.line_col.rgb, l) : V.line_col.rgb;
            float a = mode == 2 ? max(V.alpha, l * V.line_col.a) : l * (layer == 0 ? 1.0 : V.line_col.a);
            a *= cover;
            acc += (1.0 - acc_a) * a * c;
            acc_a += (1.0 - acc_a) * a;
            if (acc_a > 0.98) break;
            float tn = crossing(o, d, tt + 2.0 * V.pixel * max(tt, 1e-3), span.y, steps, closest, tclose, skim);
            if (tn < 0.0) break;
            tt = tn;
            x = o + tt * d;
            cover = 1.0;
            N = normal_at(x, max(0.5 * cell0, 0.5 * V.pixel * tt));
        }
        if (acc_a < 0.004) discard;
        t.color = float4(acc / acc_a, acc_a);
        return t;
    }
    Paint paint;
    paint.ok = false;
    paint.rough = -1.0;
    if (V.p_n > 0) paint = paint_at(x, N);
    if (paint.ok) base = paint.colour;
    float3 xs = x;  // from here on in the world
    x = to_world(x);
    N = turn_world(N);
    Vv = turn_world(Vv);
    if (mode == 3) {  // Lit: the film's key light, sky and shadow map, in linear HDR
        float3 Lk = normalize(G.key_dir.xyz);
        float3 albedo = pow(base, float3(2.2));
        float rough = V.own.x >= 0.0 ? V.own.x : G.rough, metallic = V.own.x >= 0.0 ? V.own.y : G.metallic;
        if (V.look.x >= 0.0) {  // the material's own look (MPM sand, snow, mud): its roughness and mottling
            rough = V.look.x;
            metallic = 0.0;
            float foot = V.pixel * max(tt, 1e-3);  // the pixel's size here: finer octaves fade out (no shimmer)
            float3 X = rest_at(xs);  // textures in the material's rest place: they move with it
            float m = 0.0, wsum = 0.0, s = V.look.y;
            for (int o = 0; o < 3; ++o, s *= 0.25) {
                float w = smoothstep(2.0 * foot, 4.0 * foot, s) / float(1 << o);
                m += w * (vnoise(X / s) - 0.5);
                wsum += 1.0 / float(1 << o);
            }
            albedo = lerp(albedo, pow(V.look2.rgb, float3(2.2)), saturate(0.5 + m / max(wsum, 1e-3)) * V.look.z);
            rough = saturate(rough * (1.0 + 0.6 * m / max(wsum, 1e-3)));  // damp and dry, wetter and drier patches
            if (V.look3.x > 0.0) {  // snow: micro relief, ice's F0, wrap, glints
                float3 Ns = micro_normal(N, X, V.look3.y, V.look3.w, foot);
                float sh = shadow_at(x, N, Lk);
                // sky occlusion from the field: how far the surface along N falls short of open space, 1-4 cm out;
                // at least half the sky stays (light diffuses through snow: a hole in it is blue, never black)
                float occl = 0.0;
                for (int k = 1; k <= 4; ++k) {
                    float d = 0.01 * float(k);
                    occl += max(d - sdf(to_store(x + N * d)), 0.0) / d * exp2(-float(k));
                }
                t.color = float4(shade_snow(albedo, rough, V.look3.x, V.look4.rgb,
                                            spark_lobe(X, foot, V.look3.z, Ns, normalize(Lk + Vv), rough, N), Ns,
                                            Vv, Lk, G.key_col.rgb, sh, x, clamp(1.0 - occl, 0.5, 1.0)), cover);
                return t;
            }
        }
        if (paint.ok && paint.rough >= 0.0) { rough = paint.rough; metallic = paint.metal; }
        wet_surface(albedo, rough, N, x, wet_at(x, N) * (1.0 - metallic));
        t.color = float4(shade_m(albedo, rough, metallic, N, Vv, Lk, G.key_col.rgb, shadow_at(x, N, Lk), x), cover);
        if (paint.ok) t.color.rgb += paint.glow;
        return t;
    }
    float3 L = normalize(F.light.xyz);
    if (F.lighting != 0) {
        t.color = float4(solid_other(F.lighting, Nv, base), cover);
        return t;
    }
    t.color = float4(studio(base, N, Vv, L), cover);
    return t;
}
