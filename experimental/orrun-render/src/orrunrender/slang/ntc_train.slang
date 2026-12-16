// SPDX-License-Identifier: GPL-3.0-or-later
// Neural texture tier: the bake (ntc.py NtcTrainer). Trains one store's latent tiles and MLP on its decoded texels,
// on the GPU, without PyTorch: a forward + backward kernel per sample, a split-K GEMM for the weight gradients, Adam.
// The network and the latent reads are the decoder's (ntc.slang, field.slang ntc_grid), in float32; the neighbour
// tiles come from a table (ntc.py neighbour_table = field_tiles.neighbour_tile = the GPU's nb_tile).
//
// Weights here are float32, one row per output with its bias last: W1 H x (IN + 1), W2 H x (H + 1), W3 OUT x (H + 1)
// (ntc.py packs them into the decoder's half layout).

import ntc_cfg;

static const int W1N = NTC_H * (NTC_IN + 1);
static const int W2N = NTC_H * (NTC_H + 1);
static const int W2 = W1N;
static const int W3 = W1N + W2N;
static const int ROW = 2097152;  // 1D kernels: index = tid.x + tid.y * ROW (ntc.py ROW)

uniform RWStructuredBuffer<float> g_lat;       // latents, float, grid g of tile t texel i channel c at lat0[g] + (t res^2 + i) C + c
uniform RWStructuredBuffer<float> g_lat_grad;
uniform StructuredBuffer<int> g_nbt;           // per tile 9: neighbour tile at ((dv + 1) * 3 + du + 1), -1 none
uniform StructuredBuffer<float> g_tgt;         // per texel 8 targets 0..1
uniform StructuredBuffer<float> g_chw;         // 8 channel weights (0 for a channel the store doesn't have)
uniform RWStructuredBuffer<float> g_w;         // MLP (layout above)
uniform RWStructuredBuffer<float> g_x;         // per batch sample: features (IN)
uniform RWStructuredBuffer<float> g_h1;        // hidden 1 (H), after ReLU
uniform RWStructuredBuffer<float> g_h2;
uniform RWStructuredBuffer<float> g_d1;        // d loss / d pre-activation, layer 1 (H)
uniform RWStructuredBuffer<float> g_d2;
uniform RWStructuredBuffer<float> g_d3;        // output layer (OUT)
uniform RWStructuredBuffer<float> g_loss;      // per sample: weighted squared error
uniform RWStructuredBuffer<float> g_out;       // decode_all: per texel 8 outputs
uniform int4 g_res;                            // latent res per grid
uniform int4 g_lat0;                           // first float of each grid in g_lat
uniform int g_r;                               // texel tile resolution
uniform int g_n;                               // texels (tiles r^2)
uniform int g_batch;
uniform uint g_seed;
uniform int g_mode;                            // 0 plain, 1 quantisation noise, 2 latents frozen (already quantised)
uniform int g_first;                           // decode_all: first texel

uint pcg(uint v)
{
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

float rnd(uint a, uint b) { return float(pcg(a ^ pcg(b)) >> 8) * (1.0 / 16777216.0); }

// A grid's 4 bilinear taps (float index of channel 0, weight) at in-tile uv: field.slang ntc_grid (and tile_read's
// bilinear filter) with the neighbour table. Latent grid g: res g_res[g], base g_lat0[g]; the texels: res g_r, base 0.
void taps(int res, int base, int nc, int t, float2 uv, out int at[4], out float aw[4])
{
    float x = uv.x * float(res) - 0.5;
    float y = uv.y * float(res) - 0.5;
    float fx = floor(x);
    float fy = floor(y);
    float tx = x - fx;
    float ty = y - fy;
    int ix0 = int(fx);
    int iy0 = int(fy);
    for (int q = 0; q < 4; q++)
    {
        int ix = ix0 + (q & 1);
        int iy = iy0 + (q >> 1);
        int du = int(floor(float(ix) / float(res)));
        int dv = int(floor(float(iy) / float(res)));
        int tt = (du == 0 && dv == 0) ? t : g_nbt[t * 9 + (dv + 1) * 3 + du + 1];
        int lx = ix - du * res;
        int ly = iy - dv * res;
        if (tt < 0)
        {
            tt = t;
            lx = clamp(ix, 0, res - 1);
            ly = clamp(iy, 0, res - 1);
        }
        at[q] = base + ((tt * res + ly) * res + lx) * nc;
        aw[q] = ((q & 1) == 1 ? tx : 1.0 - tx) * ((q >> 1) == 1 ? ty : 1.0 - ty);
    }
}

float latent(int k, uint s)
{
    float v = clamp(g_lat[k], -1.0, 1.0);
    if (g_mode == 1) v += (rnd(uint(k), s) - 0.5) * (2.0 / 15.0);
    return v;
}

void features(int t, float2 uv, uint s, out float f[NTC_IN], out int at[12], out float aw[12])
{
    for (int k = 0; k < NTC_IN; k++) f[k] = 0.0;
    int nc[3] = { NTC_C0, NTC_C1, NTC_C2 };
    int off = 0;
    for (int g = 0; g < 3; g++)
    {
        int a[4];
        float w[4];
        taps(g_res[g], g_lat0[g], nc[g], t, uv, a, w);
        for (int q = 0; q < 4; q++)
        {
            at[g * 4 + q] = a[q];
            aw[g * 4 + q] = w[q];
            for (int c = 0; c < nc[g]; c++) f[off + c] += w[q] * latent(a[q] + c, s);
        }
        off += nc[g];
    }
    ntc_positional(uv, g_res.x, f);
}

void forward(float f[NTC_IN], out float h1[NTC_H], out float h2[NTC_H], out float o[NTC_OUT])
{
    for (int j = 0; j < NTC_H; j++)
    {
        int row = j * (NTC_IN + 1);
        float a = g_w[row + NTC_IN];
        for (int k = 0; k < NTC_IN; k++) a += g_w[row + k] * f[k];
        h1[j] = max(a, 0.0);
    }
    for (int j = 0; j < NTC_H; j++)
    {
        int row = W2 + j * (NTC_H + 1);
        float a = g_w[row + NTC_H];
        for (int k = 0; k < NTC_H; k++) a += g_w[row + k] * h1[k];
        h2[j] = max(a, 0.0);
    }
    for (int c = 0; c < NTC_OUT; c++)
    {
        int row = W3 + c * (NTC_H + 1);
        float a = g_w[row + NTC_H];
        for (int k = 0; k < NTC_H; k++) a += g_w[row + k] * h2[k];
        o[c] = 1.0 / (1.0 + exp(-a));
    }
}

int2 texel_at(int i) { return int2(i % g_r, (i / g_r) % g_r); }

// The full tier's value at in-tile uv: the bilinear read of the texels across brick borders (tile_read, filter
// "bilinear"); what the network learns everywhere in the tile, not only at texel centres (between them, a network
// trained on centres alone drew a grid: 4090 run 49740552263).
void target(int t, float2 uv, out float y[NTC_OUT])
{
    int a[4];
    float w[4];
    taps(g_r, 0, NTC_OUT, t, uv, a, w);
    for (int c = 0; c < NTC_OUT; c++) y[c] = 0.0;
    for (int q = 0; q < 4; q++)
        for (int c = 0; c < NTC_OUT; c++) y[c] += w[q] * g_tgt[a[q] + c];
}

// One batch sample: a random point in a random tile, forward, backward; activations and deltas out for the weight
// GEMMs, latent gradients scattered (atomics)
[shader("compute")]
[numthreads(64, 1, 1)]
void fwd_bwd(uint3 tid: SV_DispatchThreadID)
{
    int s = int(tid.x);
    if (s >= g_batch) return;
    int i = int(pcg(uint(s) ^ pcg(g_seed)) % uint(g_n));  // integer draw: every texel of a large store (> 2^24)
    int t = i / (g_r * g_r);
    float2 uv = (float2(texel_at(i)) + float2(rnd(uint(s), g_seed ^ 0x9E3779B9u), rnd(uint(s), g_seed ^ 0x85EBCA6Bu)))
                / float(g_r);
    float y[NTC_OUT];
    target(t, uv, y);
    float f[NTC_IN];
    int at[12];
    float aw[12];
    features(t, uv, g_seed * 7919u + 1u, f, at, aw);
    float h1[NTC_H];
    float h2[NTC_H];
    float o[NTC_OUT];
    forward(f, h1, h2, o);
    float d3[NTC_OUT];
    for (int c = 0; c < NTC_OUT; c++) d3[c] = 0.0;
    float loss = 0.0;
    for (int c = 0; c < NTC_OUT; c++)
    {
        float e = o[c] - y[c];
        float w = g_chw[c];
        loss += w * e * e;
        d3[c] = 2.0 * w * e * o[c] * (1.0 - o[c]) / float(g_batch * NTC_OUT);
        g_d3[s * NTC_OUT + c] = d3[c];
    }
    g_loss[s] = loss;
    float d2[NTC_H];
    for (int k = 0; k < NTC_H; k++) d2[k] = 0.0;
    for (int k = 0; k < NTC_H; k++)
    {
        float a = 0.0;
        for (int c = 0; c < NTC_OUT; c++) a += g_w[W3 + c * (NTC_H + 1) + k] * d3[c];
        d2[k] = h2[k] > 0.0 ? a : 0.0;
        g_d2[s * NTC_H + k] = d2[k];
        g_h2[s * NTC_H + k] = h2[k];
    }
    float d1[NTC_H];
    for (int k = 0; k < NTC_H; k++) d1[k] = 0.0;
    for (int k = 0; k < NTC_H; k++)
    {
        float a = 0.0;
        for (int j = 0; j < NTC_H; j++) a += g_w[W2 + j * (NTC_H + 1) + k] * d2[j];
        d1[k] = h1[k] > 0.0 ? a : 0.0;
        g_d1[s * NTC_H + k] = d1[k];
        g_h1[s * NTC_H + k] = h1[k];
    }
    for (int k = 0; k < NTC_IN; k++) g_x[s * NTC_IN + k] = f[k];
    if (g_mode == 2) return;
    // latent gradients: d loss / d feature k, spread over the taps (clamp: none past +-1, as torch.clamp)
    int nc[3] = { NTC_C0, NTC_C1, NTC_C2 };
    int off = 0;
    for (int g = 0; g < 3; g++)
    {
        for (int c = 0; c < nc[g]; c++)
        {
            float dx = 0.0;
            for (int j = 0; j < NTC_H; j++) dx += g_w[j * (NTC_IN + 1) + off + c] * d1[j];
            for (int q = 0; q < 4; q++)
            {
                int k = at[g * 4 + q] + c;
                float v = g_lat[k];
                if (v > -1.0 && v < 1.0)
                {
                    float unused;
                    InterlockedAdd(g_lat_grad[k], dx * aw[g * 4 + q], unused);
                }
            }
        }
        off += nc[g];
    }
}

// Weight gradients: G[m][n] += sum_s D[s][m] A[s][n] (n == N: 1, the bias), over one slice of the batch (split K)
uniform RWStructuredBuffer<float> g_gD;
uniform RWStructuredBuffer<float> g_gA;
uniform RWStructuredBuffer<float> g_grad;
uniform int g_M;
uniform int g_N;
uniform int g_goff;          // first float of this layer in g_grad
uniform int g_slice;         // samples a slice

groupshared float sD[16][17];
groupshared float sA[16][17];

[shader("compute")]
[numthreads(16, 16, 1)]
void wgrad(uint3 gid: SV_GroupID, uint3 lt: SV_GroupThreadID)
{
    int m = int(gid.y) * 16 + int(lt.y);
    int n = int(gid.x) * 16 + int(lt.x);
    int s0 = int(gid.z) * g_slice;
    int s1 = min(s0 + g_slice, g_batch);
    float acc = 0.0;
    for (int sb = s0; sb < s1; sb += 16)
    {
        int s = sb + int(lt.y);
        int mm = int(gid.y) * 16 + int(lt.x);
        sD[lt.y][lt.x] = (s < s1 && mm < g_M) ? g_gD[s * g_M + mm] : 0.0;
        sA[lt.y][lt.x] = (s < s1 && n < g_N) ? g_gA[s * g_N + n] : ((s < s1 && n == g_N) ? 1.0 : 0.0);
        GroupMemoryBarrierWithGroupSync();
        for (int k = 0; k < 16; k++) acc += sD[k][lt.y] * sA[k][lt.x];
        GroupMemoryBarrierWithGroupSync();
    }
    if (m < g_M && n <= g_N)
    {
        float unused;
        InterlockedAdd(g_grad[g_goff + m * (g_N + 1) + n], acc, unused);
    }
}

// Adam over one parameter array (grads zeroed after)
uniform RWStructuredBuffer<float> g_p;
uniform RWStructuredBuffer<float> g_g;
uniform RWStructuredBuffer<float> g_m1;
uniform RWStructuredBuffer<float> g_m2;
uniform int g_count;
uniform float g_lr;
uniform float g_bc1;          // 1 - beta1^t
uniform float g_bc2;

[shader("compute")]
[numthreads(256, 1, 1)]
void adam(uint3 tid: SV_DispatchThreadID)
{
    int k = int(tid.x) + int(tid.y) * ROW;
    if (k >= g_count) return;
    float g = g_g[k];
    float m1 = 0.9 * g_m1[k] + 0.1 * g;
    float m2 = 0.999 * g_m2[k] + 0.001 * g * g;
    g_m1[k] = m1;
    g_m2[k] = m2;
    g_p[k] -= g_lr * (m1 / g_bc1) / (sqrt(m2 / g_bc2) + 1.0e-8);
    g_g[k] = 0.0;
}

// Latents to their 4-bit values (in place)
[shader("compute")]
[numthreads(256, 1, 1)]
void quantise(uint3 tid: SV_DispatchThreadID)
{
    int k = int(tid.x) + int(tid.y) * ROW;
    if (k >= g_count) return;
    g_p[k] = round((clamp(g_p[k], -1.0, 1.0) + 1.0) * 7.5) / 7.5 - 1.0;
}

// Decode texels g_first.. (float32, the trained latents as they are): scoring
[shader("compute")]
[numthreads(64, 1, 1)]
void decode_all(uint3 tid: SV_DispatchThreadID)
{
    int s = int(tid.x) + int(tid.y) * ROW;
    int i = g_first + s;
    if (s >= g_batch || i >= g_n) return;
    int t = i / (g_r * g_r);
    float2 uv = (float2(texel_at(i)) + 0.5) / float(g_r);
    float f[NTC_IN];
    int at[12];
    float aw[12];
    features(t, uv, 0u, f, at, aw);
    float h1[NTC_H];
    float h2[NTC_H];
    float o[NTC_OUT];
    forward(f, h1, h2, o);
    for (int c = 0; c < NTC_OUT; c++) g_out[s * NTC_OUT + c] = o[c];
}
