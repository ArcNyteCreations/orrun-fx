// SPDX-License-Identifier: GPL-3.0-or-later
// 3x3 singular value decomposition for the sims (MPM plasticity), F = U diag(s) V^T with U, V rotations
// (det +1). Method of McAdams et al. 2011 ("Computing the singular value decomposition of 3x3 matrices with
// minimal branching and elementary floating point operations"): Jacobi eigenvectors of F^T F give V, the
// eigenvalues sorted from largest down, then a Givens QR of F V gives U and the singular values on R's diagonal.
// s[0] >= s[1] >= |s[2]|; only s[2] may be negative (an inverted F), as the MPM papers expect. Exact rotations
// (not McAdams's approximate ones): a few more flops, no quaternion bookkeeping, float32 accurate to ~1e-6.
module svd3;

static const int SWEEPS = 6;

// a Jacobi rotation in the (p, q) plane that zeroes A[p][q] of a symmetric A: A <- J^T A J, V <- V J
void jacobi(inout float3x3 A, inout float3x3 V, int p, int q)
{
    float apq = A[p][q];
    if (abs(apq) < 1.0e-30) return;
    float theta = (A[q][q] - A[p][p]) / (2.0 * apq);
    float t = (theta >= 0.0 ? 1.0 : -1.0) / (abs(theta) + sqrt(theta * theta + 1.0));
    float c = 1.0 / sqrt(t * t + 1.0);
    float s = t * c;
    float3x3 J = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    J[p][p] = c; J[q][q] = c; J[p][q] = s; J[q][p] = -s;
    A = mul(transpose(J), mul(A, J));
    V = mul(V, J);
}

void swap_cols(inout float3x3 V, inout float3 e, int a, int b)
{
    float t = e[a]; e[a] = e[b]; e[b] = t;
    for (int r = 0; r < 3; r++)
    {
        float x = V[r][a];
        V[r][a] = -V[r][b];  // one column negated: V stays a rotation
        V[r][b] = x;
    }
}

// rows a and b of B rotated so that B[b][col] = 0 (B <- G B), U <- U G^T
void givens(inout float3x3 B, inout float3x3 U, int a, int b, int col)
{
    float x = B[a][col], y = B[b][col];
    float r = sqrt(x * x + y * y);
    float c = 1.0, s = 0.0;
    if (r > 1.0e-30) { c = x / r; s = y / r; }
    float3 ra = B[a], rb = B[b];
    B[a] = c * ra + s * rb;
    B[b] = -s * ra + c * rb;
    for (int i = 0; i < 3; i++)
    {
        float ua = U[i][a], ub = U[i][b];
        U[i][a] = c * ua + s * ub;
        U[i][b] = -s * ua + c * ub;
    }
}

public struct Svd3
{
    public float3x3 U;
    public float3 s;
    public float3x3 V;
};

public Svd3 svd3(float3x3 F)
{
    float3x3 A = mul(transpose(F), F);
    float3x3 V = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    for (int k = 0; k < SWEEPS; k++)
    {
        jacobi(A, V, 0, 1);
        jacobi(A, V, 0, 2);
        jacobi(A, V, 1, 2);
    }
    float3 e = float3(A[0][0], A[1][1], A[2][2]);
    if (e[0] < e[1]) swap_cols(V, e, 0, 1);
    if (e[0] < e[2]) swap_cols(V, e, 0, 2);
    if (e[1] < e[2]) swap_cols(V, e, 1, 2);
    if (determinant(V) < 0.0)
    {
        V[0][2] = -V[0][2]; V[1][2] = -V[1][2]; V[2][2] = -V[2][2];
    }
    float3x3 B = mul(F, V);
    float3x3 U = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    givens(B, U, 0, 1, 0);
    givens(B, U, 0, 2, 0);
    givens(B, U, 1, 2, 1);
    Svd3 r;
    r.U = U;
    r.s = float3(B[0][0], B[1][1], B[2][2]);
    r.V = V;
    return r;
}

public float3x3 diag3(float3 d) { return float3x3(d.x, 0, 0, 0, d.y, 0, 0, 0, d.z); }

// U diag(d) V^T
public float3x3 usv(float3x3 U, float3 d, float3x3 V) { return mul(U, mul(diag3(d), transpose(V))); }
