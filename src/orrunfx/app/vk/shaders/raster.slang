// SPDX-License-Identifier: GPL-3.0-or-later
// The viewport's raster layer on Vulkan (SlangPy render pipelines): backdrop, ground grid, lit meshes, thick lines,
// sphere sprites and compact-store surfels. Ported from the GL viewport's shaders (gl_viewport.py) with the same
// looks; vertex data is pulled from structured buffers (no input layouts), so one pipeline draws any mesh.
//
// Matrices are row-major float4x4 as numpy writes them (mul(M, v)); view-projections carry Vulkan's 0..1 depth.
// Every draw binds two blocks: F (the frame: camera, light, Solid's lighting, matcap) and D (this draw).
// Targets: 0 colour (rgba8 or rgba16f), 1 view-space normal (w: 1 where cavity and outline may read it, 0.7 on fine things that
// get neither).

struct Frame {
    float4x4 view_proj;
    float4x4 view;
    float4x4 proj;
    float4x4 view_rot;  // the view's rotation (3x3 in a 4x4): view-space normals
    float4 eye;  // xyz; w 1: orthographic
    float4 light;  // xyz: the studio light's direction
    float4 viewport;  // xy: target size in pixels, zw: 1/size
    int lighting;  // Solid: 0 Studio, 1 MatCap, 2 Flat
    float tint;  // MatCap takes the colour's hue
    int heat_n;
    float pad0;
    float4 heat[16];  // Heatmap's ramp stops (view_modes.VIRIDIS)
    Texture2D<float4> matcap;
    SamplerState lin;
};
ParameterBlock<Frame> F;

struct Draw {
    float4x4 model;
    float4 base;  // rgb, a: 1 - veil (see-through share)
    float4 tint;  // lines: rgba; sprites: deep colour
    float4 foam;  // sprites: fast colour; grid: major colour
    float4 extra;  // lines: x width px; sprites: x radius, y mode, zw range; grid: x extent, y fade; surfels: x shrink
    float4 centre;  // grid centre; surfels: override rgb + a flag
    uint first;  // first index (or vertex) this draw reads
    int indexed;  // 1: g_idx gives the vertices
    int stripes;  // 1: darken the end of every ring or layer (g_inside); 2: Heatmap value per vertex (extra.zw range);
                  // 3: a colour per vertex (val: r + 256 g + 65536 b), tint.rgb over it by tint.a
    int flags;  // surfels: bit 0 quantized; sprites: bit 0 alpha from tint.a
    uint chunk;  // surfels: records per chunk box
    uint lighting_override;  // 1: flat (X-ray's faint edges, Wire)
    float alpha;  // sprites, surfels: X-ray's share
    float fine;  // meshes, 1: leaves and the like, which get no cavity and no outline
    StructuredBuffer<float3> pos;
    StructuredBuffer<float3> nrm;
    StructuredBuffer<uint> idx;
    StructuredBuffer<float> val;  // inside (rings), or per-sprite value (speed, heat)
    ByteAddressBuffer rec;  // surfels: positions then records
    StructuredBuffer<float4> boxes;  // surfels: chunk boxes lo, hi
    int copies;  // meshes, 1: drawn at many places: ``place`` has three rows a copy, ``which`` and ``grown`` a value an instance
    StructuredBuffer<float4> place;
    StructuredBuffer<uint> which;
    StructuredBuffer<float> grown;
    StructuredBuffer<float4> tone;  // copies 2: what each copy's colour is times the mesh's
};
ParameterBlock<Draw> D;

struct Targets {
    float4 color : SV_Target0;
    float4 normal : SV_Target1;
};

float3 heat_ramp(float t) {
    float x = clamp(t, 0.0, 1.0) * float(F.heat_n - 1);
    int i = min(int(x), F.heat_n - 2);
    return lerp(F.heat[i].rgb, F.heat[i + 1].rgb, x - float(i));
}

float3 view_normal(float3 n) { return normalize(mul((float3x3)F.view_rot, n)); }

float3 solid_other(int lighting, float3 nv, float3 base) {
    if (lighting == 2) return base;
    float3 m = F.matcap.SampleLevel(F.lin, float2(nv.x * 0.49 + 0.5, 0.5 - nv.y * 0.49), 0.0).rgb;
    float3 b = base / max(max(base.r, max(base.g, base.b)), 1e-3);
    return m * lerp(float3(1.0), b, F.tint);
}

float3 studio(float3 col, float3 N, float3 V, float3 L) {
    float diff = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.z;
    float3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.35;
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.25;
    return col * (0.18 + 0.32 * hemi + 0.65 * diff) + spec + rim * float3(0.6, 0.7, 1.0);
}

// ---------------------------------------------------------------- backdrop
struct BgOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

BgOut full_vert(uint vid, float z) {  // a triangle over the whole target (uv 0..1, y up)
    BgOut o;
    float2 p = float2(float((vid << 1) & 2), float(vid & 2));
    o.uv = p;
    o.pos = float4(p * 2.0 - 1.0, z, 1.0);
    return o;
}

[shader("vertex")]
BgOut bg_vs(uint vid : SV_VertexID) { return full_vert(vid, 0.9999); }

[shader("fragment")]
Targets bg_fs(BgOut i) {
    float v = clamp(i.uv.y, 0.0, 1.0);
    float3 c = lerp(D.foam.rgb, D.tint.rgb, smoothstep(0.0, 1.0, v));  // bottom, top
    float2 d = i.uv - 0.5;
    c *= 1.0 - 0.35 * dot(d, d);
    Targets t;
    t.color = float4(c, 1.0);
    t.normal = float4(0.0);
    return t;
}

// ---------------------------------------------------------------- ground grid
struct GridOut { float4 pos : SV_Position; float3 world : TEXCOORD0; };

[shader("vertex")]
GridOut grid_vs(uint vid : SV_VertexID) {
    const float2 c[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(-1, 1), float2(1, -1), float2(1, 1) };
    GridOut o;
    float2 q = c[vid] * D.extra.x;
    int side = int(D.extra.z);  // 1 across X, 2 across Y: it faces a side or front view
    o.world = side == 0 ? float3(D.centre.xy + q, 0.0) : side == 1 ? D.centre.xyz + float3(0.0, q) : D.centre.xyz + float3(q.x, 0.0, q.y);
    o.pos = mul(F.view_proj, float4(o.world, 1.0));
    return o;
}

float grid_lines(float2 p, float step) {
    float2 q = p / step;
    float2 g = abs(frac(q - 0.5) - 0.5) / max(fwidth(q), float2(1e-6));
    return 1.0 - min(min(g.x, g.y), 1.0);
}

[shader("fragment")]
Targets grid_fs(GridOut i) {
    int side = int(D.extra.z);
    float2 at = side == 0 ? i.world.xy : side == 1 ? i.world.yz : i.world.xz;
    float2 mid = side == 1 ? D.centre.yz : side == 2 ? D.centre.xz : F.eye.w > 0.0 ? D.centre.xy : F.eye.xy;
    float a1 = grid_lines(at, D.extra.w);
    float a2 = grid_lines(at, D.extra.w * 5.0);
    float d = length(at - mid);
    float f = exp(-pow(d / D.extra.y, 2.0));
    float3 c = lerp(D.tint.rgb, D.foam.rgb, a2);
    float a = max(a1 * 0.55, a2) * f;
    float2 ax = abs(at) / max(fwidth(at), float2(1e-6));
    float3 across = side == 1 ? float3(0.26, 0.78, 0.55) : float3(0.85, 0.32, 0.38);
    float3 along = side == 0 ? float3(0.26, 0.78, 0.55) : float3(0.30, 0.52, 0.95);
    if (ax.y < 1.0) { c = across; a = max(a, (1.0 - ax.y) * f); }
    if (ax.x < 1.0) { c = along; a = max(a, (1.0 - ax.x) * f); }
    if (a < 0.01) discard;
    Targets t;
    t.color = float4(c, a);
    t.normal = float4(0.0);
    return t;
}

// ---------------------------------------------------------------- meshes
struct MeshOut {
    float4 pos : SV_Position;
    float3 n : NORMAL;
    float3 wpos : TEXCOORD0;
    float inside : TEXCOORD1;
    float3 rgb : TEXCOORD2;  // the mesh's own colour here (sRGB)
};

[shader("vertex")]
MeshOut mesh_vs(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) { return mesh_vert(vid, iid); }

MeshOut mesh_vert(uint vid, uint iid) {
    uint k = D.first + vid;
    uint v = D.indexed != 0 ? D.idx[k] : k;
    float4 w = mul(D.model, float4(D.pos[v], 1.0));
    MeshOut o;
    o.n = mul((float3x3)D.model, D.nrm[v]);
    if (D.copies != 0) {
        uint c = 3 * D.which[iid];
        float4 a = D.place[c], b = D.place[c + 1], e = D.place[c + 2];
        float3 p = w.xyz * D.grown[iid];
        w = float4(dot(a.xyz, p) + a.w, dot(b.xyz, p) + b.w, dot(e.xyz, p) + e.w, 1.0);
        // (the way a stretched surface faces is not the stretched way it faced)
        o.n = float3(dot(cross(b.xyz, e.xyz), o.n), dot(cross(e.xyz, a.xyz), o.n), dot(cross(a.xyz, b.xyz), o.n));
        o.n *= 1.0 / max(length(o.n), 1e-30);
    }
    o.wpos = w.xyz;
    o.inside = D.stripes != 0 ? D.val[v] : 0.0;
    o.rgb = D.base.rgb;
    if (D.stripes == 3) {  // a whole number under 2^24, which a float holds exactly
        uint q = uint(o.inside);  // (no + 0.5: from 2^23 on that rounds odd numbers up, and red 255 becomes 0)
        float3 own = float3(q & 255, (q >> 8) & 255, q >> 16) / 255.0;
        if (D.copies == 2) own = saturate(own * D.tone[D.which[iid]].rgb);
        o.rgb = lerp(own, D.tint.rgb, D.tint.a);
        o.inside = 0.0;
    }
    o.pos = mul(F.view_proj, w);
    return o;
}

[shader("fragment")]
Targets mesh_fs(MeshOut i) {
    float3 col = i.rgb;
    if (D.stripes == 2) {
        col = heat_ramp((i.inside - D.extra.z) / max(D.extra.w - D.extra.z, 1e-9));  // Heatmap: a value per vertex
    } else if (D.stripes == 1) {
        float x = frac(i.inside), aa = max(fwidth(i.inside), 1e-4);
        float late = smoothstep(0.78 - aa, 0.78 + aa, x) * (1.0 - smoothstep(1.0 - aa, 1.0, x));
        col *= lerp(1.0, 0.55, late);
    }
    // (no normal of its own, as where the sides of a thin slab became one: the face's)
    float3 N = i.n / max(length(i.n), 1e-6), V = normalize(F.eye.xyz - i.wpos), L = normalize(F.light.xyz);
    // thin sheets show both sides: mirror the normal onto the side of the face you see (continuous, no seams)
    float3 Ng = normalize(cross(ddx(i.wpos), ddy(i.wpos)));
    if (dot(Ng, V) < 0.0) Ng = -Ng;
    N = normalize(N - 2.0 * min(dot(N, Ng), 0.0) * Ng + 1e-6 * Ng);
    float3 Nv = view_normal(N);
    Targets t;
    t.normal = float4(Nv, D.fine > 0.0 ? 0.7 : 1.0);
    int lighting = D.lighting_override != 0 ? 2 : F.lighting;
    if (lighting != 0) {
        t.color = float4(solid_other(lighting, Nv, col), D.base.a);
        return t;
    }
    t.color = float4(studio(col, N, V, L), D.base.a);
    return t;
}

// ---------------------------------------------------------------- light sheets
// Windows and other sheets in their points' colours: drawn ``ss`` times as fine on their own picture, far ones first, so that small
// letters and thin lines stay readable; then laid over the view.
struct SheetArgs {
    Texture2D<float> depth;  // the view's: what stands in front hides them
    int2 origin;  // where the view starts in its target
    int ss;
    int pad;
};
ParameterBlock<SheetArgs> SheetIn;
struct SheetsArgs { Texture2D<float4> fine; int2 origin; int ss; int pad; };
ParameterBlock<SheetsArgs> SheetsIn;

[shader("fragment")]
float4 sheet_fs(MeshOut i) : SV_Target0 {
    if (i.pos.z > SheetIn.depth.Load(int3(int2(i.pos.xy) / SheetIn.ss + SheetIn.origin, 0))) discard;
    return float4(i.rgb, D.base.a);
}

// Over Rendered's moving frames, which leave no depth: hidden by what each pixel's camera ray hit
struct TracedArgs { StructuredBuffer<float4> hit; int width; int ss; };
ParameterBlock<TracedArgs> TracedIn;

[shader("fragment")]
float4 sheet_traced_fs(MeshOut i) : SV_Target0 {
    int2 p = int2(i.pos.xy) / TracedIn.ss;
    float4 c = mul(F.view_proj, float4(TracedIn.hit[p.y * TracedIn.width + p.x].xyz, 1.0));
    if (c.w > 0.0 && i.pos.z * c.w > c.z) discard;
    return float4(i.rgb, D.base.a);
}

[shader("fragment")]
Targets sheets_over_fs(BgOut i) {
    int2 at = (int2(i.pos.xy) - SheetsIn.origin) * SheetsIn.ss;
    float4 sum = 0.0;
    for (int y = 0; y < SheetsIn.ss; y++)
        for (int x = 0; x < SheetsIn.ss; x++) sum += SheetsIn.fine.Load(int3(at + int2(x, y), 0));
    Targets t;
    t.color = sum / float(SheetsIn.ss * SheetsIn.ss);
    t.normal = 0.0;
    return t;
}

// ---------------------------------------------------------------- reference pictures
struct PictureArgs {
    Texture2D<float4> image;
    SamplerState lin;
    float4 corner[4];  // lower left, lower right, upper right, upper left
    float4 how;  // x opacity, y 1: behind everything
};
ParameterBlock<PictureArgs> PictureIn;
struct PictureOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

[shader("vertex")]
PictureOut picture_vs(uint vid : SV_VertexID) {
    const uint at[6] = { 0, 1, 2, 0, 2, 3 };
    const float2 uv[4] = { float2(0, 1), float2(1, 1), float2(1, 0), float2(0, 0) };
    PictureOut o;
    o.pos = mul(F.view_proj, float4(PictureIn.corner[at[vid]].xyz, 1.0));
    if (PictureIn.how.y > 0.0) o.pos.z = o.pos.w * 0.99999;
    o.uv = uv[at[vid]];
    return o;
}

[shader("fragment")]
Targets picture_fs(PictureOut i) {
    Targets t;
    t.color = PictureIn.image.Sample(PictureIn.lin, i.uv);
    t.color.a *= PictureIn.how.x;
    if (t.color.a < 0.004) discard;
    t.normal = 0.0;
    return t;
}

// The outline round the selected object: ``mask`` is that object drawn alone (its normal target: alpha 0 = not there)
struct OutlineArgs { Texture2D<float4> mask; float4 line; float4 key; float width; float pad; };
ParameterBlock<OutlineArgs> OutlineIn;

[shader("fragment")]
Targets outline_fs(BgOut i) {
    int2 p = int2(i.pos.xy);
    if (OutlineIn.mask.Load(int3(p, 0)).a > 0.5) discard;
    float near = 0.0, wide = 0.0;
    for (int k = 0; k < 16; k++) {
        float2 o;
        sincos(float(k) * 0.3926991, o.x, o.y);
        near = max(near, step(0.5, OutlineIn.mask.Load(int3(p + int2(round(o * OutlineIn.width)), 0)).a));
        near = max(near, step(0.5, OutlineIn.mask.Load(int3(p + int2(round(o * OutlineIn.width * 0.5)), 0)).a));
        wide = max(wide, step(0.5, OutlineIn.mask.Load(int3(p + int2(round(o * (OutlineIn.width + 1.0))), 0)).a));
    }
    if (near + wide < 0.5) discard;
    Targets t;
    t.color = near > 0.5 ? OutlineIn.line : OutlineIn.key;  // a dark rim outside it: it reads on any shot
    t.normal = 0.0;
    return t;
}

// ---------------------------------------------------------------- thick lines
// Each segment (a pair of points) becomes a screen-space quad ``width`` pixels wide with square caps, cut at the
// camera plane (the GL viewport's geometry shader). Six vertices a segment; the fragment fades the outer half pixel.
struct LineOut { float4 pos : SV_Position; float across : TEXCOORD0; float half_w : TEXCOORD1; };

[shader("vertex")]
LineOut line_vs(uint vid : SV_VertexID) {
    uint s = vid / 6, c = vid % 6;
    float4 a = mul(F.view_proj, float4(D.pos[D.first + 2 * s], 1.0));
    float4 b = mul(F.view_proj, float4(D.pos[D.first + 2 * s + 1], 1.0));
    LineOut o;
    o.half_w = 0.5 * D.extra.x + 0.5;
    o.across = 0.0;
    const float near = 1e-5;
    if (a.w <= near && b.w <= near) { o.pos = float4(2.0, 2.0, 2.0, 1.0); return o; }
    if (a.w <= near) a = lerp(a, b, (near - a.w) / (b.w - a.w));
    if (b.w <= near) b = lerp(b, a, (near - b.w) / (a.w - b.w));
    float3 na = a.xyz / a.w, nb = b.xyz / b.w;
    float2 vp = F.viewport.xy;
    float2 d = (nb.xy - na.xy) * vp * 0.5;
    float l = length(d);
    d = l > 1e-9 ? d / l : float2(1.0, 0.0);
    float w = o.half_w;  // half width plus half a pixel of fade
    float2 off = float2(-d.y, d.x) * w * 2.0 / vp, ext = d * w * 2.0 / vp;
    na.xy -= ext;
    nb.xy += ext;
    const int end[6] = { 0, 0, 1, 1, 0, 1 };
    const float side[6] = { -1.0, 1.0, -1.0, -1.0, 1.0, 1.0 };
    float3 p = end[c] == 0 ? na : nb;
    o.pos = float4(p.xy + side[c] * off, p.z, 1.0);
    o.across = side[c] * w;
    return o;
}

[shader("fragment")]
Targets line_fs(LineOut i) {
    float a = clamp(i.half_w - abs(i.across) + 0.5, 0.0, 1.0);
    if (D.extra.x <= 1.5) a = 1.0;  // hairlines: solid, as GL's 1 px lines
    Targets t;
    t.color = float4(D.tint.rgb, D.tint.a * a);
    t.normal = float4(0.0);
    return t;
}

// ---------------------------------------------------------------- sphere sprites (particles, smoke, debris)
struct SphereOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float3 vcentre : TEXCOORD1;
    float value : TEXCOORD2;
};

static const float2 QUAD[6] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(-1, 1), float2(1, -1), float2(1, 1) };

[shader("vertex")]
SphereOut sphere_vs(uint vid : SV_VertexID) { return sphere_vert(vid); }

SphereOut sphere_vert(uint vid) {
    uint k = D.first + vid / 6;
    SphereOut o;
    o.uv = QUAD[vid % 6];
    float4 vc = mul(F.view, float4(D.pos[k], 1.0));
    o.vcentre = vc.xyz;
    o.value = D.indexed != 0 ? D.val[k] : 0.0;  // indexed: has values
    o.pos = mul(F.proj, float4(vc.xy + o.uv * D.extra.x, vc.z, 1.0));
    return o;
}

struct DepthTargets {
    float4 color : SV_Target0;
    float4 normal : SV_Target1;
    float depth : SV_Depth;
};

[shader("fragment")]
DepthTargets sphere_fs(SphereOut i) {
    float r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) discard;
    float radius = D.extra.x;
    float3 N = float3(i.uv, sqrt(1.0 - r2));
    float3 p = i.vcentre + N * radius;
    float4 clip = mul(F.proj, float4(p, 1.0));
    DepthTargets t;
    t.depth = clip.z / clip.w;
    t.normal = float4(N, 1.0);
    float3 L = normalize(D.centre.xyz);  // the light in view space
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, normalize(L + float3(0, 0, 1))), 0.0), 64.0);
    int mode = int(D.extra.y);
    float alpha = D.alpha;
    if (mode == 2) { t.color = float4(D.tint.rgb * (1.0 - 0.35 * r2 * r2), alpha); return t; }
    float s = clamp(i.value / 1.5, 0.0, 1.0);
    float3 base = lerp(D.tint.rgb, D.foam.rgb, s * 0.85);
    if (mode == 1) {
        base = heat_ramp((i.value - D.extra.z) / max(D.extra.w - D.extra.z, 1e-9));
        t.color = float4(base * (0.62 + 0.45 * diff), alpha);
        return t;
    }
    float fres = pow(1.0 - N.z, 2.5);
    t.color = float4(base * (0.45 + 0.6 * diff) + spec * 0.5 + fres * 0.3 * float3(0.7, 0.9, 1.0), alpha);
    return t;
}

// ---------------------------------------------------------------- surfels (compact splat store records)
// Positions: float32 xyz (12 bytes) or uint16 xyz steps of the chunk box (6 bytes) at the start of ``rec``;
// records (20 bytes: rotation smallest-three, log scale f16 x3, albedo f16 x3, then the rest) from D.first bytes.
struct SurfOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float3 n : NORMAL;
    float3 wpos : TEXCOORD1;
    float3 col : COLOR;
};

float4 unpack_rot(uint bits) {
    int big = int(bits >> 30u);
    float3 c = float3(float((bits >> 20u) & 1023u), float((bits >> 10u) & 1023u), float(bits & 1023u));
    c = (c / 511.5 - 1.0) * 0.70710678118654752;
    float w = sqrt(max(1.0 - dot(c, c), 0.0));
    float4 q = big == 0 ? float4(w, c) : big == 1 ? float4(c.x, w, c.yz) : big == 2 ? float4(c.xy, w, c.z) : float4(c, w);
    return normalize(q);
}

float half_at(uint byte_off) {
    uint word = D.rec.Load(byte_off & ~3u);
    uint h = (byte_off & 2u) != 0 ? (word >> 16) : (word & 0xffffu);
    return f16tof32(h);
}

[shader("vertex")]
SurfOut surfel_vs(uint vid : SV_VertexID) {
    uint k = vid / 6;
    SurfOut o;
    o.uv = QUAD[vid % 6];
    float3 centre;
    if ((D.flags & 1) != 0) {
        uint b0 = 6 * k;
        float3 q = float3(half_bits(b0), half_bits(b0 + 2), half_bits(b0 + 4)) / 65535.0;
        uint ch = 2 * (k / D.chunk);
        float3 lo = D.boxes[ch].xyz, hi = D.boxes[ch + 1].xyz;
        centre = lo + q * (hi - lo);
    } else {
        centre = asfloat(D.rec.Load3(12 * k));
    }
    uint r = D.first + 20 * k;
    float4 q = unpack_rot(D.rec.Load(r));
    float w = q.x, x = q.y, y = q.z, z = q.w;
    float3 ax = float3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y));
    float3 ay = float3(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x));
    o.n = float3(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
    float2 s = exp(float2(half_at(r + 4), half_at(r + 6))) * D.extra.x;
    o.wpos = centre + o.uv.x * s.x * ax + o.uv.y * s.y * ay;
    o.col = float3(half_at(r + 10), half_at(r + 12), half_at(r + 14));
    o.pos = mul(F.view_proj, float4(o.wpos, 1.0));
    return o;
}

float half_bits(uint byte_off) {  // a uint16 as a float (quantized positions)
    uint word = D.rec.Load(byte_off & ~3u);
    return float((byte_off & 2u) != 0 ? (word >> 16) : (word & 0xffffu));
}

[shader("fragment")]
Targets surfel_fs(SurfOut i) {
    float r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) discard;
    float3 col = D.centre.a > 0.0 ? D.centre.rgb : i.col;
    float3 V = normalize(F.eye.xyz - i.wpos);
    float3 N = dot(i.n, V) < 0.0 ? -i.n : i.n;
    float3 Nv = view_normal(N);
    Targets t;
    t.normal = float4(Nv, 1.0);
    if (F.lighting != 0) {
        t.color = float4(solid_other(F.lighting, Nv, col) * (1.0 - 0.15 * r2), D.alpha);
        return t;
    }
    float3 L = normalize(F.light.xyz);
    float diff = max(dot(N, L), 0.0);
    float hemi = 0.5 + 0.5 * N.z;
    t.color = float4(col * (0.22 + 0.3 * hemi + 0.6 * diff) * (1.0 - 0.25 * r2), D.alpha);
    return t;
}


