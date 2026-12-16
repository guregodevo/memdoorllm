// xg.cu: a routed NVFP4 expert product modelled on vLLM's sm120 _expert_gemm
// (vllm/models/inkling2/nvidia/ops/moe_sm120.py), alone, against a CPU reference.
//
// One block a (tile, 64 weight rows): a tile is up to TILE rows of one expert,
// as vLLM's plan lays them out (tiles[t] the expert, tiles[MAX + t] the end of
// its rows, tiles[2 MAX] the count). Four warps, 16 weight rows each, one
// m16n8k64 block-scaled FP4 MMA (kind::mxf4nvf4, ue4m3 scales a 16 values) a
// 64 values of K, the weights as A, the tile's rows as B. The weights are kept
// in the MMA's fragment order: a lane's four registers for one K step are one
// 16-byte load, the warp's 512 bytes contiguous; no shared memory, no barrier.
//
// XG_LAYOUT=ggml runs it on ggml's block_nvfp4 instead (kernel xgb). Finding 366.
//
//   nvcc -O3 -gencode arch=compute_120a,code=sm_120a -o xg xg.cu && ./xg T K [CALLS] [--check]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static constexpr int E = 128, N = 2304, TOPK = 8;

__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// W: [E][N/16][K/64][32] uint4, a lane's a0..a3; WS: [E][N/16][K/64][16] uint32,
// a weight row's 4 scales of the step; X: [rows][K/2] packed e2m1, low nibble
// first; XS: [rows][K/16] ue4m3; out: [rows][N] f32.
template <int K, int TILE, int UNROLL>
__global__ void __launch_bounds__(128) xg(const uint4 *__restrict__ W, const uint32_t *__restrict__ WS,
                                          const uint8_t *__restrict__ X, const uint8_t *__restrict__ XS,
                                          float *__restrict__ out, const int *__restrict__ tiles, int max_ctas) {
    const int t = blockIdx.x;
    if (t >= tiles[2 * max_ctas]) {
        return;
    }
    const int e = tiles[t], row_end = tiles[max_ctas + t];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, tig = lane % 4;
    const int ng = blockIdx.z * 4 + warp;
    constexpr int KS = K / 64, NB = (TILE + 7) / 8;
    const uint4 *wp = W + ((size_t) (e * (N / 16) + ng) * KS) * 32 + lane;
    const uint32_t *sp = WS + ((size_t) (e * (N / 16) + ng) * KS) * 16 + (g + (lane % 2) * 8);
    const int r0 = t * TILE;
    float acc[NB][4] = {};
    static_assert(KS % UNROLL == 0, "UNROLL divides K/64");
    const uint8_t *xr[NB], *xsr[NB];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
        const int row = r0 + nb * 8 + g;
        xr[nb] = X + (size_t) row * (K / 2) + tig * 4;
        xsr[nb] = XS + (size_t) row * (K / 16);
    }
    for (int s0 = 0; s0 < KS; s0 += UNROLL) {
        // A group's loads first, then its products: UNROLL steps of weights in flight a warp.
        uint4 a[UNROLL];
        uint32_t sa[UNROLL], b0[UNROLL][NB], b1[UNROLL][NB], sb[UNROLL][NB];
#pragma unroll
        for (int u = 0; u < UNROLL; u++) {
            a[u] = __ldg(wp + (s0 + u) * 32);
            sa[u] = __ldg(sp + (s0 + u) * 16);
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                b0[u][nb] = __ldg((const uint32_t *) (xr[nb] + (s0 + u) * 32));
                b1[u][nb] = __ldg((const uint32_t *) (xr[nb] + (s0 + u) * 32 + 16));
                sb[u][nb] = __ldg((const uint32_t *) (xsr[nb] + (s0 + u) * 4));
            }
        }
#pragma unroll
        for (int u = 0; u < UNROLL; u++) {
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                mma_fp4(acc[nb], a[u], b0[u][nb], b1[u][nb], sa[u], sb[u][nb]);
            }
        }
    }
    const int n = ng * 16 + g;
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int row = r0 + nb * 8 + tig * 2 + (c & 1);
            if (row < row_end && row < r0 + TILE) {
                out[(size_t) row * N + n + (c >> 1) * 8] = acc[nb][c];
            }
        }
    }
}

// The same product on ggml's block_nvfp4 (36 bytes: 4 ue4m3 scales, then 32
// bytes, 8 a 16-value scale group, low nibble value j, high j + 8) for both
// weights [E][N][K/64] and activations [rows][K/64]. Within a scale group the
// order of values is free if A and B share it, so a lane's a0 is the group
// tig/2's bytes 4 tig.., a2 the group 2 + tig/2's bytes 16 + 4 tig..: raw loads.
template <int K, int TILE, int UNROLL>
__global__ void __launch_bounds__(128) xgb(const uint8_t *__restrict__ W, const uint8_t *__restrict__ X,
                                           float *__restrict__ out, const int *__restrict__ tiles, int max_ctas) {
    const int t = blockIdx.x;
    if (t >= tiles[2 * max_ctas]) {
        return;
    }
    const int e = tiles[t], row_end = tiles[max_ctas + t];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, tig = lane % 4;
    const int n0 = (blockIdx.z * 4 + warp) * 16;
    constexpr int KS = K / 64, NB = (TILE + 7) / 8, BS = 36;
    const uint8_t *w0 = W + ((size_t) e * N + n0 + g) * KS * BS;
    const uint8_t *w1 = w0 + (size_t) 8 * KS * BS;
    const uint8_t *ws = (lane % 2) ? w1 : w0;
    const int r0 = t * TILE;
    const uint8_t *xr[NB];
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
        xr[nb] = X + (size_t) (r0 + nb * 8 + g) * KS * BS;
    }
    float acc[NB][4] = {};
    static_assert(KS % UNROLL == 0, "UNROLL divides K/64");
    for (int s0 = 0; s0 < KS; s0 += UNROLL) {
        uint4 a[UNROLL];
        uint32_t sa[UNROLL], b0[UNROLL][NB], b1[UNROLL][NB], sb[UNROLL][NB];
#pragma unroll
        for (int u = 0; u < UNROLL; u++) {
            const int o = (s0 + u) * BS;
            a[u].x = __ldg((const uint32_t *) (w0 + o + 4 + 4 * tig));
            a[u].y = __ldg((const uint32_t *) (w1 + o + 4 + 4 * tig));
            a[u].z = __ldg((const uint32_t *) (w0 + o + 20 + 4 * tig));
            a[u].w = __ldg((const uint32_t *) (w1 + o + 20 + 4 * tig));
            sa[u] = __ldg((const uint32_t *) (ws + o));
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                b0[u][nb] = __ldg((const uint32_t *) (xr[nb] + o + 4 + 4 * tig));
                b1[u][nb] = __ldg((const uint32_t *) (xr[nb] + o + 20 + 4 * tig));
                sb[u][nb] = __ldg((const uint32_t *) (xr[nb] + o));
            }
        }
#pragma unroll
        for (int u = 0; u < UNROLL; u++) {
#pragma unroll
            for (int nb = 0; nb < NB; nb++) {
                mma_fp4(acc[nb], a[u], b0[u][nb], b1[u][nb], sa[u], sb[u][nb]);
            }
        }
    }
#pragma unroll
    for (int nb = 0; nb < NB; nb++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int row = r0 + nb * 8 + tig * 2 + (c & 1);
            if (row < row_end && row < r0 + TILE) {
                out[(size_t) row * N + n0 + g + (c >> 1) * 8] = acc[nb][c];
            }
        }
    }
}

// Logical codes [rows][K] (two a byte, low first) and scales [rows][K/16] to block_nvfp4 rows.
static std::vector<uint8_t> to_blocks(const std::vector<uint8_t> &codes, const std::vector<uint8_t> &sc, size_t rows, int K) {
    std::vector<uint8_t> b(rows * (K / 64) * 36, 0);
    for (size_t r = 0; r < rows; r++)
        for (int k = 0; k < K; k++) {
            const size_t li = r * K + k;
            const int code = (codes[li / 2] >> ((li & 1) * 4)) & 15;
            uint8_t *blk = &b[(r * (K / 64) + k / 64) * 36];
            const int s = (k % 64) / 16, j = k % 16;
            blk[4 + s * 8 + j % 8] |= code << ((j / 8) * 4);
            if (j == 0) blk[s] = sc[r * (K / 16) + k / 16];
        }
    return b;
}

static float e2m1(int c) {
    static const float v[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (c & 8 ? -1 : 1) * v[c & 7];
}
static float ue4m3(int b) {
    int ex = (b >> 3) & 15, m = b & 7;
    return ex ? ldexpf(1 + m / 8.0f, ex - 7) : ldexpf(m / 8.0f, -6);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("usage: xg T K [CALLS] [--check]\n");
        return 1;
    }
    const int T = atoi(argv[1]), K = atoi(argv[2]);
    int calls = 200;
    bool check = false;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--check")) check = true; else calls = atoi(argv[i]);
    }
    const int TILE = T <= 8 ? 8 : 16, rows = T * TOPK;
    const int max_ctas = std::min(E, rows) + (rows - std::min(E, rows)) / TILE, prow = max_ctas * TILE;
    std::mt19937 rng(7);
    // Logical weights: codes [E][N][K], scales [E][N][K/16]; in check mode small, else random bytes.
    const size_t wn = (size_t) E * N * K;
    std::vector<uint8_t> wc(wn / 2), wsl((size_t) E * N * K / 16);
    for (auto &b : wc) b = rng();
    for (auto &b : wsl) b = 0x30 + rng() % 16;  // 0.5 .. 1.875
    // Fragment order.
    const int KS = K / 64;
    std::vector<uint32_t> wf(wn / 8), wsf((size_t) E * (N / 16) * KS * 16);
    for (int e = 0; e < E; e++)
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++) {
                const size_t li = ((size_t) e * N + n) * K + k;
                const int code = (wc[li / 2] >> ((li & 1) * 4)) & 15;
                const int ng = n / 16, r = n % 16, s = k / 64, kk = k % 64;
                const int gg = r % 8, hi = r / 8, half = kk / 32, kin = kk % 32, tg = kin / 8, nib = kin % 8;
                const int reg = half * 2 + hi, ln = gg * 4 + tg;
                const size_t u4 = (((size_t) e * (N / 16) + ng) * KS + s) * 32 + ln;
                wf[u4 * 4 + reg] |= (uint32_t) code << (nib * 4);
            }
    for (int e = 0; e < E; e++)
        for (int n = 0; n < N; n++)
            for (int s = 0; s < KS; s++)
                for (int q = 0; q < 4; q++)
                    wsf[(((size_t) e * (N / 16) + n / 16) * KS + s) * 16 + n % 16] |=
                        (uint32_t) wsl[((size_t) e * N + n) * (K / 16) + s * 4 + q] << (8 * q);
    std::vector<uint8_t> x((size_t) prow * K / 2), xs((size_t) prow * K / 16);
    for (auto &b : x) b = rng();
    for (auto &b : xs) b = 0x30 + rng() % 16;
    // Routing: T tokens to TOPK of E each, a call's tiles as vLLM's plan lays them.
    std::vector<std::vector<int>> tl(calls);
    double used = 0;
    for (int c = 0; c < calls; c++) {
        std::vector<int> cnt(E, 0), perm(E);
        for (int i = 0; i < T; i++) {
            for (int j = 0; j < E; j++) perm[j] = j;
            for (int j = 0; j < TOPK; j++) {
                std::swap(perm[j], perm[j + rng() % (E - j)]);
                cnt[perm[j]]++;
            }
        }
        std::vector<int> v(2 * max_ctas + 2, 0);
        int nt = 0;
        for (int e = 0; e < E; e++)
            for (int left = cnt[e]; left > 0; left -= TILE) {
                v[nt] = e;
                v[max_ctas + nt] = nt * TILE + std::min(left, TILE);
                nt++;
            }
        v[2 * max_ctas] = nt;
        used += nt;
        tl[c] = v;
    }
    const char *lay = getenv("XG_LAYOUT");
    const bool blocks = lay && !strcmp(lay, "ggml");
    uint8_t *dWB = nullptr, *dXB = nullptr;
    if (blocks) {
        std::vector<uint8_t> wb = to_blocks(wc, wsl, (size_t) E * N, K), xb = to_blocks(x, xs, prow, K);
        CK(cudaMalloc(&dWB, wb.size())); CK(cudaMemcpy(dWB, wb.data(), wb.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dXB, xb.size())); CK(cudaMemcpy(dXB, xb.data(), xb.size(), cudaMemcpyHostToDevice));
    }
    uint4 *dW; uint32_t *dWS; uint8_t *dX, *dXS; float *dO; int *dT;
    CK(cudaMalloc(&dW, wf.size() * 4)); CK(cudaMemcpy(dW, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dWS, wsf.size() * 4)); CK(cudaMemcpy(dWS, wsf.data(), wsf.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dX, x.size())); CK(cudaMemcpy(dX, x.data(), x.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dXS, xs.size())); CK(cudaMemcpy(dXS, xs.data(), xs.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dO, (size_t) prow * N * 4));
    const size_t tn = 2 * max_ctas + 2;
    CK(cudaMalloc(&dT, tn * calls * 4));
    for (int c = 0; c < calls; c++) CK(cudaMemcpy(dT + tn * c, tl[c].data(), tn * 4, cudaMemcpyHostToDevice));
    dim3 grid(max_ctas, 1, N / 64);
    auto launch = [&](int c) {
        const int *tt = dT + tn * c;
#ifndef UN
#define UN 6
#endif
#define XG(KK, TT) do { if (blocks) xgb<KK, TT, UN><<<grid, 128>>>(dWB, dXB, dO, tt, max_ctas); \
                        else xg<KK, TT, UN><<<grid, 128>>>(dW, dWS, dX, dXS, dO, tt, max_ctas); } while (0)
        if (K == 2304 && TILE == 8) XG(2304, 8);
        else if (K == 2304) XG(2304, 16);
        else if (K == 1152 && TILE == 8) XG(1152, 8);
        else if (K == 1152) XG(1152, 16);
        else { printf("K %d not built\n", K); exit(1); }
    };
    launch(0);
    CK(cudaDeviceSynchronize());
    if (check) {
        std::vector<float> o((size_t) prow * N);
        CK(cudaMemcpy(o.data(), dO, o.size() * 4, cudaMemcpyDeviceToHost));
        const std::vector<int> &v = tl[0];
        double worst = 0;
        int checked = 0;
        for (int t = 0; t < std::min(v[2 * max_ctas], 4); t++) {
            const int e = v[t];
            for (int row = t * TILE; row < v[max_ctas + t]; row++)
                for (int n = 0; n < N; n += 7) {
                    double ref = 0;
                    for (int k = 0; k < K; k++) {
                        const size_t li = ((size_t) e * N + n) * K + k;
                        const float w = e2m1((wc[li / 2] >> ((li & 1) * 4)) & 15) * ue4m3(wsl[((size_t) e * N + n) * (K / 16) + k / 16]);
                        const size_t xi = (size_t) row * K + k;
                        const float a = e2m1((x[xi / 2] >> ((xi & 1) * 4)) & 15) * ue4m3(xs[(size_t) row * (K / 16) + k / 16]);
                        ref += (double) w * a;
                    }
                    const double got = o[(size_t) row * N + n];
                    worst = std::max(worst, fabs(got - ref) / (fabs(ref) + 1));
                    checked++;
                }
        }
        printf("check: %d values, worst relative error %.2e %s\n", checked, worst, worst < 1e-3 ? "OK" : "FAIL");
    }
    float best = 1e30f;
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int round = 0; round < 4; round++) {
        cudaEventRecord(a);
        for (int c = 0; c < calls; c++) launch(c);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms);
    }
    printf("xg T=%d K=%d tile %d: %.1f us a call (%d calls, %.1f tiles a call, best of 4)\n", T, K, TILE, best * 1000 / calls, calls, used / calls);
    return 0;
}
