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
    float pad0;
    float pad1;
};

struct SceneRes
{
    RaytracingAccelerationStructure g_tlas;
    StructuredBuffer<StoreInfo> g_store;
    StructuredBuffer<InstInfo> g_inst;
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
    // FR8 strands (strands.slang): round-cone pieces in their own TLAS (one identity instance of their BLAS)
    RaytracingAccelerationStructure g_hair_tlas;
    int g_n_pieces;                     // 0 = no strands (the TLAS then holds one masked-off dummy)
    StructuredBuffer<float4> g_st_a;    // per piece: end a (xyz), radius there (w)
    StructuredBuffer<float4> g_st_b;    // per piece: end b, radius
    StructuredBuffer<float4> g_st_ta;   // per piece: the curve's unit tangent at a, b
    StructuredBuffer<float4> g_st_tb;
    StructuredBuffer<int> g_st_curve;   // per piece: its curve
    StructuredBuffer<float4> g_st_hair; // per curve: absorption per unit radius (RGB), roughness
    StructuredBuffer<float4> g_st_hair2; // per curve: eumelanin, pheomelanin, cuticle tilt (degrees), 0
    StructuredBuffer<float> g_hair_e;   // hair energy table (2, 32, 32)
    // FR9 shells (field.slang): instances carried by a posed prism-tet shell sit in g_tlas under MASK_SHELL in their
    // shell's rest world; the posed tets are procedural AABBs, one BLAS a shell, under g_shell_tlas (instance = shell)
    RaytracingAccelerationStructure g_shell_tlas;
    int g_n_shells;
    StructuredBuffer<int> g_inst_shell;  // per instance: its shell (-1 = none)
    StructuredBuffer<int> g_sh_tet0;     // per shell: its first tet row
    StructuredBuffer<int4> g_tet_v;      // per tet: its 4 shell-vertex rows
    StructuredBuffer<float4> g_tet_m;    // per tet 3 rows: posed world -> rest world (A | b)
    StructuredBuffer<float4> g_sv_x;     // per shell vertex: posed position
    StructuredBuffer<float4> g_sv_a;     // per shell vertex 3 rows: blended posed -> rest map (shading normals)
    StructuredBuffer<float4> g_sv_prev;  // per shell vertex: position at the previous / next frame (motion vectors)
    StructuredBuffer<float4> g_sv_next;
    RWStructuredBuffer<float4> g_accum;
    uint g_dispatch_w;
    // FR5 levels of detail (viewport camera rays): coarser levels' rows come after every level-0 row
    int g_lod;                          // 1: coarse levels uploaded (TLAS has one instance per level, mask 1 << level)
    float g_lod_px;                     // a level is used while its cell is at most this many ray footprints
    StructuredBuffer<int> g_lv_base;    // per store x 9 levels: first global row of the level (-1 = not uploaded)
    StructuredBuffer<float4> g_inst_box; // per instance 2: its store's local box lo (w: world scale), hi (w: levels)
};

ParameterBlock<SceneRes> R;
