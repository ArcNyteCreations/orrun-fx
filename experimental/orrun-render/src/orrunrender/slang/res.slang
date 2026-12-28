// Scene resources, bound once per scene as one parameter block (R): the renderer records a frame by setting
// this block and the small per-frame constant buffer, not ~45 separate bindings. One block also gives D3D12
// one descriptor table instead of loose globals (the loose-uniform CBV overlapped g_frame on D3D12, run 1).

struct StoreInfo
{
    float cell;       // level-0 cell (local units)
    int base;         // first level-0 row in the shared brick arrays
    int levels;       // page table: L
    int top_base;     // first entry of its top grid in R.g_ix_top
    int4 top0;        // xyz: top grid's first brick
    int4 dims;        // xyz: top grid size
    int4 pad;
};

struct InstInfo
{
    int store;
    int mat;
    int nax;          // 1 = normal tiles in the facing's axes ("normal-axis")
    float eps;        // FR8: how far new rays leave its surface (world): min(1e-4, 0.05 of its smallest world cell)
    int4 r;           // tile r of colour, roughmetal, occlusion, normal (0 = none)
    int4 t0;          // first texel of its store in each channel's atlas
    float4 w2o0;      // world -> local, rows
    float4 w2o1;
    float4 w2o2;
    int4 fx;          // x = its own instance number (FR6 float channel rows in g_f_r / g_f_t0), y = its store's neural
                      // texture model + 1 (0 = texel tiles; ntc.slang), z = motion row + 1, w = its
                      // ground surface + 1 (g_gd_store; 0 = none)
};

struct GroundLayer    // ground surfaces (ground.slang, ground.py LAYER_DT): one layer of a palette
{
    int tex;          // slice of the texture arrays
    float inv_m;      // 1 / metres a tile covers
    float amp;        // metres the height map spans
    float mean;       // its mean, 0..1
    float3 tint;
    float texel;      // metres a texel of mip 0
    float height;     // the layer's height factor (its slopes scale with it)
    int tex2;         // the crag laid over it: the same again, metres wide (inv2 0: none)
    float inv2;
    float amp2;
    float mean2;
    float texel2;
    float height2;
    float light2;     // how much its light and dark count
};

struct GroundStore    // one store's surface (ground.py STORE_DT)
{
    int pal;          // its palette's first layer
    int n;            // layers
    int first;        // its first brick in g_gd_w (250 words a brick)
    int base;         // its first level-0 row
    float cell;       // the cell the textures' height was put into the geometry at (0: it was not)
    float glint;      // snow: the share of its crystals that can mirror the sun (0: none do)
    int gl_k;         // the layer that has them
    float pad;
};

struct NtcInfo        // neural texture tier (ntc.py): one store's model
{
    int4 res;         // latent grid resolution per tile, grids 0-2 (w spare)
    int4 lat;         // first nibble of each grid's latents in g_ntc_lat
    int4 w;           // x: first half of its MLP in g_ntc_w (ntc.slang layout); yzw spare
};

struct PMat
{
    float metallic;
    float roughness;
    float ior;
    float spec_level;
    float transmission;
    float coat_w;
    float coat_rough;
    float coat_ior;
    float sheen_w;
    float sheen_rough;
    float thin;      // OpenPBR thin_walled (film mode): transmission passes straight through, shadows too
    // OpenPBR additions (principled.Principled.extra), all 0 = the node as Cycles has it
    float diff_rough;  // base_diffuse_roughness (EON)
    float aniso;       // specular_roughness_anisotropy
    float coat_aniso;  // coat_roughness_anisotropy
    float coat_dark;   // coat_darkening (1 = physical darkening + roughening of the base by the coat)
    float tf_w;        // thin film weight
    float tf_thick;    // thin film thickness, micrometres
    float tf_ior;
    float disp_vd;     // Abbe number / dispersion scale (0 = no dispersion; spectral kernel only)
    float ax_x, ax_y, ax_z;  // anisotropy tangent axis (world), projected on the surface
    float opbr;        // 1 = OpenPBR semantics (coat roughening + darkening, specular weight on metal)
    float opacity;   // OpenPBR geometry_opacity (Material.opacity; mask tiles override it on fields)
    float sig_r, sig_g, sig_b;  // absorption inside a transmissive solid [1/scene unit] (OpenPBR transmission
                                // colour at transmission depth: Beer-Lambert); 0 = clear
    float pad_m;
};


// --- film mode (film.slang): meshes, lamps, subsurface, skin, relief, heroes, volumes, passes ----------------
struct LampInfo
{
    float4 sun_dir;   // w: cos of the half angle
    float4 sun_rgb;   // w: pdf (1 / solid angle)
    float4 sun_spec;  // spectral sun: sigmoid coefficients xyz, w = scale (sun_kind 1)
    int sun_on;
    int sun_lg;
    int sun_kind;
    int n_lamp_tris;  // point/spot/area lamp triangles (global rows lamp_base ..)
    int lamp_base;
    int n_lights;     // emissive triangles NEE can pick (light tree past LOCAL_LIGHTS_MAX)
    float p_sun;      // chance NEE picks the sun
    int env_lg;
    int lt_depth;     // light tree: most edges from the root to a leaf (the walks' uniform trip count)
    int env_kind;     // spectral environment: 0 none, 1 D65-shaped (g_env_spec)
    float p_env;      // chance NEE picks the HDRI (env_dim.x = 1)
    int pad2;
    float4 env_rot;   // HDRI: x, y = cos, sin of its turn about Z; z = strength; w = spectral D65 normalisation
    int4 env_dim;     // HDRI: x = 1 on, y = width, z = height (g_env_tex, g_env_cond rows bottom-up)
};

struct VolInfo
{
    float4 org;       // xyz: centre of voxel (0, 0, 0); w: 1 / voxel size
    int4 lo;          // leaf index of the leaf grid's cell (0, 0, 0); w: 1 = there is a volume
    int4 dim;         // w: has_t | has_f << 1 | soot fire << 2 (volume.py Volume.soot)
    float4 col;       // linear RGB scattering colour; w: anisotropy g
    float4 kab;       // max(1 - sqrt(absorption colour), 0); w: blackbody input
    float4 col_c;     // sigmoid spectra (spectral) of colour, w: density x unit scale
    float4 sac_c;     // ... of sqrt(absorption colour); w: temperature scale
    float4 tint;      // blackbody tint; w: temperature offset
    float4 tint_c;    // its spectrum; w: unit scale (emission per scene unit)
};

struct HeroInfo       // FR6 hero instances (bricks version 2): one row per field instance
{
    float4 clo;       // cover box (local), w = band (local units)
    float4 chi;       // w = smallest scale of the instance matrix
    float4 org;       // store origin (local); w = level-0 cell
    float4 wlo;       // world box of the instance (its bricks, a hero's cover box too)
    float4 whi;
    int priority;     // 0 = plain
    int pad0;
    int pad1;
    int pad2;
};

struct StoreLv        // per store: its coarser levels for point reads (heroes)
{
    int4 t0;          // dense top box, lowest corner in cells at the top level (w: 1 = dense top)
    int4 t1;          // highest corner
    int4 cl0;         // first global coarse apron row of levels 1..4
    int4 cl1;         // ... levels 5..8
    float4 info;      // x band (cells), y top level
};

struct SceneRes
{
    RaytracingAccelerationStructure g_tlas;
    StructuredBuffer<StoreInfo> g_store;
    StructuredBuffer<InstInfo> g_inst;
    StructuredBuffer<float4> g_inst_mo; // motion blur: per moving instance (InstInfo.fx.z - 1) MO_KEYS keys of MO_KEY_F4
                                        // rows (translation, rotation quaternion, stretch rows; motion.py keys_f4)
    StructuredBuffer<half> g_apron;     // per brick 729 corner distances in cells, x fastest
    StructuredBuffer<float4> g_blo;     // per brick local lower corner
    StructuredBuffer<int> g_nb;         // per brick 6 face neighbours (+x,-x,+y,-y,+z,-z), -1 absent
    StructuredBuffer<int4> g_bcoord;    // per brick: level-0 brick coords, w = store
    StructuredBuffer<uint> g_ix_top;
    StructuredBuffer<uint> g_ix_child;
    StructuredBuffer<int> g_store_child; // per store 8: child row base of levels 1..8 (-1 = none)
    StructuredBuffer<uint> g_ix_slot;   // per level-0 brick (global row): slot or NONE
    StructuredBuffer<uint> g_ix_bits;   // 16 words a slot
    StructuredBuffer<uint> g_ix_first;  // per slot: its first record (global)
    StructuredBuffer<int> g_e_head;
    StructuredBuffer<float4> g_e_pl;
    StructuredBuffer<int> g_b_mask;
    StructuredBuffer<int> g_b_tfirst;
    StructuredBuffer<uint> g_tex_col;   // RGBA8 (sRGB-encoded)
    StructuredBuffer<half> g_tex_rm;
    StructuredBuffer<half> g_tex_ao;
    StructuredBuffer<half> g_tex_nrm;
    StructuredBuffer<NtcInfo> g_ntc;    // neural texture tier: per model (InstInfo.fx.y - 1)
    StructuredBuffer<uint> g_ntc_lat;   // 4-bit latents, 8 a word
    StructuredBuffer<half> g_ntc_w;     // MLP weights and biases
    Texture2DArray<float4> g_gd_ca;     // ground: sRGB colour + height, a slice a material
    Texture2DArray<float4> g_gd_nr;     // ground: the normal's x, y and the roughness
    SamplerState g_gd_smp;
    StructuredBuffer<GroundLayer> g_gd_layer;
    StructuredBuffer<GroundStore> g_gd_store;
    StructuredBuffer<uint> g_gd_w;      // per ground brick 125 corner samples of 8 bytes
    int g_smooth;
    float g_seam;
    int g_ao;
    int g_filt;
    StructuredBuffer<float> g_ptab;
    StructuredBuffer<uint> g_sobol;       // 4 x 32 direction numbers
    StructuredBuffer<float4> g_mat_albedo; // per scene material
    StructuredBuffer<int> g_mat_pidx;     // per scene material: Principled row or -1 (Lambert)
    StructuredBuffer<PMat> g_pmats;
    StructuredBuffer<float4> g_p_spec;
    StructuredBuffer<float4> g_p_coat;
    StructuredBuffer<float4> g_p_sheen;
    // film mode: triangles (scene meshes first, lamp triangles from LampInfo.lamp_base), lights, lamps
    StructuredBuffer<float4> g_verts;     // w > 0: a moving vertex, its keys at g_verts_mo[(w - 1) * MO_KEYS ...]
    StructuredBuffer<float4> g_verts_mo;  // motion blur: moving vertices' keys over the shutter (motion.vertex_keys)
    StructuredBuffer<int> g_mo_tri;       // motion blur: the moving triangles, by primitive of their swept-box BLAS
    int g_mo_inst;                        // that BLAS's TLAS instance (-1: none)
    StructuredBuffer<int> g_so_tri;       // motion blur: the triangles of solid pieces, by primitive of the BLAS that holds them in their cells
    StructuredBuffer<float4> g_so_m;      // per piece SOLID_F4 rows (motion.Solids.rows)
    int g_so_inst;                        // the TLAS instance of the pieces' boxes (-1: none)
    StructuredBuffer<int4> g_tris;        // a, b, c, material
    int g_cp_first;                       // the TLAS instance of the first triangle BLAS
    StructuredBuffer<int4> g_cp_i;        // per triangle instance from there on: its first triangle, its matrix in g_cp_m (-1: none),
                                          // where its own attributes stand in g_mg_a, which slots those are (bits)
    StructuredBuffer<float4> g_cp_m;      // a mesh copy's local-to-world matrix, 3 rows
    StructuredBuffer<float4> g_cp_v;      // motion blur: how far a copy moves over the shutter (w: when it is in its place), by its row / 3 in g_cp_m
    int g_cp_mo;                          // 1: there are such copies
    StructuredBuffer<float4> g_vn;        // per vertex of a smooth mesh its normal, 0 0 0: flat (read if g_has_vn)
    int g_has_vn;
    StructuredBuffer<float> g_tri_area;
    StructuredBuffer<float> g_tri_pmf;    // NEE power share; negative = one-sided emitter (a lamp)
    StructuredBuffer<int> g_light_tri;
    StructuredBuffer<float4> g_lt_lo;     // light tree (render.LightTree)
    StructuredBuffer<float4> g_lt_hi;
    StructuredBuffer<float> g_lt_power;
    StructuredBuffer<int4> g_lt_link;     // child_a, child_b, parent, -
    StructuredBuffer<int> g_lt_leaf_of;
    StructuredBuffer<int> g_lt_light_of_tri;
    StructuredBuffer<float4> g_mat_emit;  // per material: emitted radiance (RGB)
    StructuredBuffer<float4> g_mat_espec; // spectral: emitter kind / coefficients (xyz), w = scale or K
    StructuredBuffer<int4> g_mat_info;    // light group, emitter kind, -, -
    StructuredBuffer<float4> g_spot_a;    // per material: beam direction, cos half angle (< -1.5 none)
    StructuredBuffer<float4> g_spot_b;    // lamp centre, spot_smooth
    StructuredBuffer<LampInfo> g_lamps;
    StructuredBuffer<float4> g_lx;        // what is on the lamps and in their way, and light portals (lampfx.py table)
    // subsurface and skin per material: (weight, ior, roughness, -), radius rgb, skin a, skin b
    StructuredBuffer<float4> g_mat_sss;
    StructuredBuffer<float4> g_mat_sss_r;
    StructuredBuffer<float4> g_mat_ska;
    StructuredBuffer<float4> g_mat_skb;
    StructuredBuffer<float4> g_skin_ta;   // skin tables a, b per nm (orrunrender.skin.tables)
    StructuredBuffer<float4> g_skin_tb;
    StructuredBuffer<float4> g_skin_epi;  // layered skin: epidermis slab (rc, tc, rd, td) table (skin.epidermis_buffer)
    // FR6 float tile channels (field_gpu.FCHANNELS): per instance NF tile r / first texel
    StructuredBuffer<int> g_f_r;
    StructuredBuffer<int> g_f_t0;
    StructuredBuffer<half> g_tex_f3;
    StructuredBuffer<float> g_tex_ph;
    StructuredBuffer<float2> g_b_dh;      // per level-0 brick: relief depth bound (cells), slope bound
    StructuredBuffer<int2> g_inst_sg;     // per instance: its store's singular points (first, count)
    StructuredBuffer<float4> g_sg_p;      // w: spiral sign
    StructuredBuffer<int2> g_b_cr;        // C2 creases: per level-0 brick (first, count) into g_cr_idx
    StructuredBuffer<int> g_cr_idx;
    StructuredBuffer<float4> g_cr_a;      // segment ends (store-local)
    StructuredBuffer<float4> g_cr_b;
    StructuredBuffer<float4> g_cr_dw;     // depth at a, at b, half width at a, at b (mm)
    StructuredBuffer<float4> g_sg_n;
    float g_mm_unit;                      // scene units per millimetre
    float g_px_angle;                     // radians per pixel (relief footprint fade; 0 = off)
    // FR6 hero instances
    StructuredBuffer<HeroInfo> g_hero;
    StructuredBuffer<int> g_heroes;
    StructuredBuffer<StoreLv> g_store_lv;
    StructuredBuffer<half> g_cl_apron;    // coarser levels' aprons (heroes' point reads)
    int g_n_hero;
    int g_n_inst;                         // field instances
    // FR6 volume
    StructuredBuffer<VolInfo> g_vol;
    StructuredBuffer<int> g_vol_leaf;
    StructuredBuffer<float> g_vol_maj;
    StructuredBuffer<float> g_vol_dens;
    StructuredBuffer<float> g_vol_temp;
    StructuredBuffer<float> g_vol_flame;
    StructuredBuffer<float4> g_bb_tab;
    // rain on surfaces (scene.WetMap): [0] corner xy, columns a unit, wet past the map; [1] columns nx, ny, column size;
    // [2] time [s] and rain [mm/h] that rings the puddles
    StructuredBuffer<float4> g_wet_info;
    StructuredBuffer<float2> g_wet;       // per column: top height, wet 0..1, on to 2 in a puddle
    // a black hole and the stars behind everything (orrunrender/hole.py BlackHole.rows, Stars.rows; hole.slang)
    StructuredBuffer<float4> g_hole;
    StructuredBuffer<float4> g_stars;
    // the night sky (orrunrender/night.py arrays; night.slang)
    StructuredBuffer<float4> g_night;
    StructuredBuffer<float4> g_night_star;
    StructuredBuffer<int> g_night_cell;
    StructuredBuffer<uint> g_night_map;
    StructuredBuffer<float4> g_portal;    // see-through portals (portal.slang)
    StructuredBuffer<float4> g_cam;       // the film camera (lens.slang; orrunrender/lens.py rows)
    // film.slang FEAT_VIS: per material what it is hidden from (VIS_* bits), which light groups light it, which it lets by,
    // and as a light its own group (-1: none); one more row at the end for the sun
    StructuredBuffer<int4> g_vis;
    StructuredBuffer<float4> g_line;      // FEAT_LINE: per material 2 rows: line colour, width [px]; what draws lines
    RWStructuredBuffer<float4> g_film_a;  // FEAT_ALPHA: per pixel 4 rows (film.py ALPHA_ROWS)
    // looks made of nodes (matgraph.slang): per material its program (-1: none), first number, -, slot of N; the numbers;
    // per mesh vertex its first row of attributes
    StructuredBuffer<int4> g_mg_m;
    StructuredBuffer<float> g_mg_u;
    StructuredBuffer<int> g_mg_v;
    StructuredBuffer<float4> g_mg_a;
    // spectral tables: CIE 1931 per nm (xyz), D65 per nm
    StructuredBuffer<float4> g_cmf;
    StructuredBuffer<float> g_d65;
    // spectral film mode (sigmoid-polynomial coefficients)
    StructuredBuffer<float4> g_mat_refl;   // per material: reflectance coefficients xyz
    StructuredBuffer<float4> g_mat_sss_rc; // per material: subsurface radius spectrum xyz, w = its largest RGB channel
    StructuredBuffer<float4> g_env_spec;   // [0]: environment emitter coefficients xyz, w = scale; [1..3]: the sky's
                                           // zenith, horizon and ground (g_sky kind 1)
    StructuredBuffer<float4> g_tex_coef;   // per colour texel: its spectrum's coefficients xyz
    StructuredBuffer<float4> g_sky;        // the world: see sky_rgb
    StructuredBuffer<float4> g_env_tex;    // HDRI texels (rgb radiance, w = sampling density, mean 1), rows bottom-up
    StructuredBuffer<float> g_env_marg;    // its marginal CDF over rows (height + 1)
    StructuredBuffer<float> g_env_cond;    // each row's conditional CDF (width + 1 per row)
    StructuredBuffer<float4> g_sp;         // rows 0-2: the uplifted primaries; 3-5: the inverse of their RGB matrix
    // render passes (render.PASS_*) and light groups
    RWStructuredBuffer<float4> g_passes;
    RWStructuredBuffer<float4> g_lg;
    int g_use_passes;
    // film: the denoiser's guides from the film samples' own first hits (film.py guides=True): per pixel the sums
    // of albedo (diffuse + glossy + transmission colour; w = hits) at [pix] and of the shading normal at [npix + pix]
    RWStructuredBuffer<float4> g_guide;
    int g_use_guides;
    RWStructuredBuffer<float4> g_half;  // adaptive sampling (film): the odd samples' sum, for the error estimate
    StructuredBuffer<int> g_active;     // adaptive sampling: the pixels still sampling (FilmFrame.adapt_n of them)
    int g_thin;                           // film: some Principled material is thin-walled and transmissive
    // FR8 strands (strands.slang): round-cone pieces in their own TLAS (one identity instance of their BLAS)
    RaytracingAccelerationStructure g_hair_tlas;
    int g_n_pieces;                     // 0 = no strands (the TLAS then holds one masked-off dummy)
    StructuredBuffer<float4> g_st_a;    // per piece: end a (xyz), radius there (w)
    StructuredBuffer<float4> g_st_b;    // per piece: end b, radius
    StructuredBuffer<float4> g_st_ta;   // per piece: the curve's unit tangent at a, b
    StructuredBuffer<float4> g_st_tb;
    StructuredBuffer<float4> g_st_mo;     // motion blur: moving pieces' ends at the shutter's keys (renderer.strand_arrays)
    StructuredBuffer<int> g_st_curve;   // per piece: its curve
    StructuredBuffer<float4> g_st_hair; // per curve: absorption per unit radius (RGB), roughness
    StructuredBuffer<float4> g_st_hair2; // per curve: eumelanin, pheomelanin, cuticle tilt (degrees), its row in g_vis
    StructuredBuffer<float> g_hair_e;   // hair energy table (2, 32, 32)
    // things that glow (glow.slang): instance 0 the round cones' boxes, 1 the energy surfaces' triangles
    RaytracingAccelerationStructure g_fx_tlas;
    StructuredBuffer<float4> g_vol_fx;  // per volume 4 rows: glow colour, strength; second colour; first leaf cell; 1 where g_vol_rgb counts, how deep what glows is
    StructuredBuffer<float> g_vol_glow; // what the free glow follows, per voxel (as g_vol_dens)
    StructuredBuffer<float4> g_vol_rgb; // VOL_TINT: per voxel 2 rows: scattering colour; glow [radiance per metre]
    StructuredBuffer<uint2> g_vol_vel;  // VOL_MOVES: per leaf row 64 velocities [voxels a frame], three halves each
    StructuredBuffer<float> g_vol_lp;   // VOL_LIGHT: per leaf cell (as g_vol_maj): the chance per volume that a light sample lands there
    StructuredBuffer<float> g_vol_lc;   // the glowing leaf cells: their chances added up
    StructuredBuffer<int2> g_vol_li;    // ... and (volume, cell in it); row 0: (how many, 0)
    StructuredBuffer<float4> g_gl_a;    // per cone: end a, radius there
    StructuredBuffer<float4> g_gl_b;    // per cone: end b, radius
    StructuredBuffer<float4> g_gl_va;   // per cone: how far end a moves while the shutter is open
    StructuredBuffer<float4> g_gl_vb;
    StructuredBuffer<float4> g_gl_c;    // per cone: reflectance, material
    StructuredBuffer<float4> g_gl_e;    // per cone: radiance, light group
    StructuredBuffer<int4> g_en_tri;    // per energy triangle: a, b, c, its surface
    StructuredBuffer<float4> g_en_v;    // per energy vertex: position, brightness
    StructuredBuffer<float4> g_en_n;    // normal, red of its tint
    StructuredBuffer<float4> g_en_p;    // where the pattern has it, green and blue of its tint
    StructuredBuffer<float4> g_en_s;    // per surface 7 rows (glow.py EnergySurface.rows)
    StructuredBuffer<float4> g_en_hit;  // per hit 2 rows: centre, ring radius; width, strength
    // FR9 shells (field.slang): instances carried by a posed prism-tet shell sit in g_tlas under MASK_SHELL in their
    // shell's rest world; the posed tets are procedural AABBs, one BLAS a shell, under g_shell_tlas (instance = shell)
    RaytracingAccelerationStructure g_shell_tlas;
    int g_n_shells;
    StructuredBuffer<int> g_inst_shell;  // per instance: its shell (-1 = none)
    StructuredBuffer<int> g_sh_tet0;     // per shell: its first tet row
    StructuredBuffer<int> g_sh_on;       // per shell: 1 + the instance drawn on its sheet itself (ShellMap.on_sheet), 0 = none
    StructuredBuffer<int4> g_tet_v;      // per tet: its 4 shell-vertex rows
    StructuredBuffer<float4> g_tet_m;    // per tet 3 rows: posed world -> rest world (A | b)
    StructuredBuffer<float4> g_sv_x;     // per shell vertex: posed position
    StructuredBuffer<float4> g_sv_a;     // per shell vertex 3 rows: blended posed -> rest map (shading normals)
    StructuredBuffer<float4> g_sv_prev;  // per shell vertex: position at the previous / next frame (motion vectors)
    StructuredBuffer<float4> g_sv_next;
    StructuredBuffer<float4> g_sv_mo;    // motion blur: moving shell vertices' keys over the shutter (w of g_sv_x > 0)
    StructuredBuffer<float4> g_sv_rest;  // per shell vertex: rest position (a moving tet's map is rebuilt from it)
    StructuredBuffer<float4> g_sv_wr;    // per shell vertex: how far each of the three wrinkle sets is in (one row: none)
    RWStructuredBuffer<float4> g_accum;
    uint g_dispatch_w;
    // FR5 levels of detail (viewport camera rays): coarser levels' rows come after every level-0 row
    int g_lod;                          // 1: coarse levels uploaded (TLAS has one instance per level, mask 1 << level)
    float g_lod_px;                     // a level is used while its cell is at most this many ray footprints
    StructuredBuffer<int> g_lv_base;    // per store x 9 levels: first global row of the level (-1 = not uploaded)
    StructuredBuffer<float4> g_inst_box; // per instance 2: its store's local box lo (w: world scale), hi (w: levels)
};

ParameterBlock<SceneRes> R;

// The world (scene.Sky): g_sky[0].x kind 0 = the constant environment (the frame's env), 1 = the ground/horizon/zenith
// gradient of orrunfx.look.World (Cycles' world in render/blender_look.py: horizon + (zenith - horizon) max(z, 0)^0.6
// + (ground - horizon) max(-z, 0)^0.35, z = the direction's world Z); rows 1-3 its zenith, horizon, ground radiance.
float3 sky_weights(float z)
{
    if (z >= 0.0)
    {
        float a = pow(min(z, 1.0), 0.6);
        return float3(a, 1.0 - a, 0.0);
    }
    float b = pow(min(-z, 1.0), 0.35);
    return float3(0.0, 1.0 - b, b);
}

float3 sky_rgb(float3 d, float3 env)
{
    if (R.g_sky[0].x < 0.5) return env;
    float3 w = sky_weights(d.z);
    return w.x * R.g_sky[1].xyz + w.y * R.g_sky[2].xyz + w.z * R.g_sky[3].xyz;
}

// --- the HDRI world (scene.EnvMap, orrunrender.envmap): Cycles' equirectangular mapping, world Z up ---------------
static const float ENV_PI = 3.14159265358979;

bool env_map_on() { return R.g_lamps[0].env_dim.x != 0; }

// direction -> (u, v) in [0, 1] (v = 1 straight up; Cycles: +X the image's centre), the direction turned by
// +env_rot about Z first (a Mapping node's Z rotation); envmap.directions_to_uv
float2 env_uv(float3 d)
{
    float4 r = R.g_lamps[0].env_rot;
    float x = d.x * r.x - d.y * r.y;
    float y = d.x * r.y + d.y * r.x;
    return float2(atan2(-y, x) / (2.0 * ENV_PI) + 0.5, atan2(d.z, sqrt(x * x + y * y)) / ENV_PI + 0.5);
}

float3 env_dir(float2 uv)
{
    float4 r = R.g_lamps[0].env_rot;
    float phi = (uv.x - 0.5) * 2.0 * ENV_PI;
    float lat = (uv.y - 0.5) * ENV_PI;
    float x = cos(lat) * cos(phi);
    float y = -cos(lat) * sin(phi);
    return float3(x * r.x + y * r.y, -x * r.y + y * r.x, sin(lat));
}

// the texel's RGB radiance, bilinear (u wraps, v clamps), times the strength (envmap.bilinear)
float3 env_map_rgb(float3 d)
{
    int4 dim = R.g_lamps[0].env_dim;
    int w = dim.y;
    int h = dim.z;
    float2 uv = env_uv(d);
    float x = uv.x * float(w) - 0.5;
    float y = clamp(uv.y * float(h) - 0.5, 0.0, float(h - 1));
    float fx0 = floor(x);
    int x0 = int(fx0);
    int y0 = min(int(floor(y)), h - 1);
    float fx = x - fx0;
    float fy = y - float(y0);
    int x1 = (x0 + 1) % w;
    x0 = (x0 % w + w) % w;
    x1 = (x1 + w) % w;
    int y1 = min(y0 + 1, h - 1);
    float3 c = (1.0 - fx) * (1.0 - fy) * R.g_env_tex[y0 * w + x0].xyz + fx * (1.0 - fy) * R.g_env_tex[y0 * w + x1].xyz
               + (1.0 - fx) * fy * R.g_env_tex[y1 * w + x0].xyz + fx * fy * R.g_env_tex[y1 * w + x1].xyz;
    return c * R.g_lamps[0].env_rot.z;
}

// solid-angle pdf of sampling d from the map (without the pick chance p_env): density / (2 pi^2 cos(latitude))
float env_map_pdf(float3 d)
{
    int4 dim = R.g_lamps[0].env_dim;
    float2 uv = env_uv(d);
    int ix = clamp(int(uv.x * float(dim.y)), 0, dim.y - 1);
    int iy = clamp(int(uv.y * float(dim.z)), 0, dim.z - 1);
    float c = sqrt(max(1.0 - d.z * d.z, 0.0));
    if (c <= 1.0e-6) return 0.0;
    return R.g_env_tex[iy * dim.y + ix].w / (2.0 * ENV_PI * ENV_PI * c);
}

// --- motion blur (motion.py): the sample's moment in the shutter and where moving instances are then -------------
static const int MO_KEYS = 3;
static const int MO_KEY_F4 = 5;
static float g_time = 0.0;  // this path's moment in the shutter, [0, 1) (film.slang sets it per camera sample)

float4 q_slerp(float4 a, float4 b, float f)
{
    float d = dot(a, b);
    if (d < 0.0)
    {
        b = -b;
        d = -d;
    }
    if (d > 0.9995) return normalize(lerp(a, b, f));
    float th = acos(min(d, 1.0));
    return (sin((1.0 - f) * th) * a + sin(f * th) * b) / sin(th);
}

float3x3 q_matrix(float4 q)
{
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return float3x3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
                    2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
                    2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y));
}

float3x3 mo_inverse3(float3x3 m)
{
    float3 a = m[0], b = m[1], c = m[2];
    float3 r0 = cross(b, c), r1 = cross(c, a), r2 = cross(a, b);
    float inv = 1.0 / dot(a, r0);
    return transpose(float3x3(r0, r1, r2)) * inv;
}

// instance ``inst`` as the path sees it: a moving one (fx.z > 0) at the path's moment, its world -> local rows
// rebuilt from the interpolated keys (motion.at: translation and stretch linear, rotation slerped)
InstInfo inst_at(int inst)
{
    InstInfo ii = R.g_inst[inst];
    if (ii.fx.z <= 0) return ii;
    int base = (ii.fx.z - 1) * MO_KEYS * MO_KEY_F4;
    float x = clamp(g_time, 0.0, 1.0) * float(MO_KEYS - 1);
    int k = min(int(x), MO_KEYS - 2);
    float f = x - float(k);
    int a = base + k * MO_KEY_F4;
    int b = a + MO_KEY_F4;
    float3 t = lerp(R.g_inst_mo[a].xyz, R.g_inst_mo[b].xyz, f);
    float4 q = q_slerp(R.g_inst_mo[a + 1], R.g_inst_mo[b + 1], f);
    float3x3 sm = float3x3(lerp(R.g_inst_mo[a + 2].xyz, R.g_inst_mo[b + 2].xyz, f),
                           lerp(R.g_inst_mo[a + 3].xyz, R.g_inst_mo[b + 3].xyz, f),
                           lerp(R.g_inst_mo[a + 4].xyz, R.g_inst_mo[b + 4].xyz, f));
    float3x3 l2w = mul(q_matrix(q), sm);
    float3x3 w2l = mo_inverse3(l2w);
    float3 tl = -mul(w2l, t);
    ii.w2o0 = float4(w2l[0], tl.x);
    ii.w2o1 = float4(w2l[1], tl.y);
    ii.w2o2 = float4(w2l[2], tl.z);
    return ii;
}

// a ray met at a candidate box of instance ``inst``: moving instances sit in the TLAS as world-space swept boxes
// (identity transform), so their object ray is the world ray, taken into the instance at the path's moment
void inst_ray(int inst, inout float3 o, inout float3 d)
{
    if (R.g_inst[inst].fx.z <= 0) return;
    InstInfo ii = inst_at(inst);
    float4 o4 = float4(o, 1.0);
    o = float3(dot(ii.w2o0, o4), dot(ii.w2o1, o4), dot(ii.w2o2, o4));
    d = float3(dot(ii.w2o0.xyz, d), dot(ii.w2o1.xyz, d), dot(ii.w2o2.xyz, d));
}
