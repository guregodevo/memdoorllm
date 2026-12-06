#!/usr/bin/env python3
"""gdn-tiles.py LLAMA_SRC_DIR: ggml-cuda's GATED_DELTA_NET reads a tile of tokens' q, k, v, g and beta into
shared memory once a block when the node's op_params[1] is 1, and steps through them from there. The
kernel as it is gives each warp one column of a head's state and reads every token's q and k from
global memory in the token loop: a prefill of the 27B (1,124 tokens) spent 48.9 of 365.8 ms of
kernels there, about 1 ms a layer, on an RTX 5090 (vLLM's chunked kernel: 7.8 ms). Each warp here
keeps two columns, so their reductions overlap, and a block holds 16 columns, so the eight blocks of
a head read its q and k from global memory eight times rather than 32. A thread issues a tile's loads
together into registers, the next tile's while this one is computed: loaded one at a time into shared
memory, a tile still waited on memory once a token (40.9 ms, 2026-12-01). Every column does the same
arithmetic in the same order as before: the results are the same bits. S_v 128 and no KDA only;
op_params[1] 1 takes 8 warps of 2 columns a block, 2-5 other layouts (for measuring), all the kernel's bits.
6 and 7 hold a column's rows in 4 or 8 lanes, its sums partly in a lane: fewer shuffles, results that
differ from the kernel's by rounding. 0, the default, runs the kernel as it was. Applied after gdn-inplace.py. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/gated_delta_net.cu"
s = p.read_text()
MARK = "// memdoorllm: gdn-tiles"
if MARK in s:
    sys.exit(0)
if "// memdoorllm: gdn-inplace" not in s:
    sys.exit("gdn-tiles: apply gdn-inplace.py first")

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"gdn-tiles: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
// A block: NW warps of CPW columns each, for one head of one sequence; TT tokens a tile.
template <int S_v, int NW, int CPW, int TT>
__global__ void __launch_bounds__(32 * NW, 1)
gated_delta_net_tiled_cuda(const float * q, const float * k, const float * v, const float * g,
                           const float * beta, const float * curr_state, float * dst, float * state_out,
                           int64_t H, int64_t n_tokens, int64_t n_seqs,
                           int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
                           int64_t sb1, int64_t sb2, int64_t sb3,
                           const uint3 neqk1_magic, const uint3 rq3_magic, float scale) {
    constexpr int warp_size     = 32;
    constexpr int rows_per_lane = S_v / warp_size;
    constexpr int COLS          = NW * CPW;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of 32");

    __shared__ float sq[TT][S_v];
    __shared__ float sk[TT][S_v];
    __shared__ float sv[TT][COLS];
    __shared__ float sg[TT];
    __shared__ float sb[TT];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      warp     = threadIdx.y;
    const int      tid      = warp * warp_size + lane;
    const int      col0     = blockIdx.z * COLS;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    float *       attn_data        = dst + (sequence * n_tokens * H + h_idx) * S_v;
    const int64_t state_offset     = (sequence * H + h_idx) * S_v * S_v;
    float *       state            = (state_out ? state_out : dst + attn_score_elems) + state_offset;
    const float * cs               = curr_state + state_offset;

    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous
    float s_shard[CPW][rows_per_lane];
#pragma unroll
    for (int c = 0; c < CPW; c++) {
        const int col = col0 + warp * CPW + c;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            s_shard[c][r] = cs[col * S_v + r * warp_size + lane];
        }
    }

    // A tile's loads, issued together into registers: the next tile's are in
    // flight while this one is computed.
    constexpr int THREADS = NW * warp_size;
    constexpr int PER     = TT * S_v / THREADS;   // q and k values a thread loads a tile
    constexpr int PER_V   = (TT * COLS + THREADS - 1) / THREADS;
    static_assert(TT * S_v % THREADS == 0, "a tile of q and k splits evenly over the block");
    float rq[PER], rk[PER], rv[PER_V], rg = 0.0f, rb = 0.0f;
    auto fetch = [&](int64_t t0) {
        const int nt = (int) min((int64_t) TT, n_tokens - t0);
#pragma unroll
        for (int j = 0; j < PER; j++) {
            const int idx = tid + j * THREADS;
            const int tt  = idx / S_v;
            if (tt < nt) {
                const int64_t off = iq3 * sq3 + (t0 + tt) * sq2 + iq1 * sq1 + idx % S_v;
                rq[j] = q[off];
                rk[j] = k[off];
            }
        }
#pragma unroll
        for (int j = 0; j < PER_V; j++) {
            const int idx = tid + j * THREADS;
            const int tt  = idx / COLS;
            if (idx < TT * COLS && tt < nt) {
                rv[j] = v[sequence * sv3 + (t0 + tt) * sv2 + h_idx * sv1 + col0 + idx % COLS];
            }
        }
        if (tid < nt) {
            const int64_t off = sequence * sb3 + (t0 + tid) * sb2 + h_idx * sb1;
            rg = g[off];
            rb = beta[off];
        }
    };
    auto stash = [&](int nt) {
#pragma unroll
        for (int j = 0; j < PER; j++) {
            const int idx = tid + j * THREADS;
            if (idx / S_v < nt) {
                sq[idx / S_v][idx % S_v] = rq[j];
                sk[idx / S_v][idx % S_v] = rk[j];
            }
        }
#pragma unroll
        for (int j = 0; j < PER_V; j++) {
            const int idx = tid + j * THREADS;
            if (idx < TT * COLS && idx / COLS < nt) {
                sv[idx / COLS][idx % COLS] = rv[j];
            }
        }
        if (tid < nt) {
            sg[tid] = rg;
            sb[tid] = rb;
        }
    };

    fetch(0);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += TT) {
        const int nt = (int) min((int64_t) TT, n_tokens - t0);
        __syncthreads();
        stash(nt);
        __syncthreads();
        if (t0 + TT < n_tokens) {
            fetch(t0 + TT);
        }

        for (int tt = 0; tt < nt; tt++) {
            float k_reg[rows_per_lane];
            float q_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = sk[tt][r * warp_size + lane];
                q_reg[r] = sq[tt][r * warp_size + lane];
            }
            const float g_val    = expf(sg[tt]);
            const float beta_val = sb[tt];

            float kv_col[CPW];
#pragma unroll
            for (int c = 0; c < CPW; c++) {
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_shard += s_shard[c][r] * k_reg[r];
                }
                kv_col[c] = warp_reduce_sum<warp_size>(kv_shard);
            }
            float attn_partial[CPW];
#pragma unroll
            for (int c = 0; c < CPW; c++) {
                const float delta_col = (sv[tt][warp * CPW + c] - g_val * kv_col[c]) * beta_val;
                attn_partial[c] = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r]    = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                    attn_partial[c] += s_shard[c][r] * q_reg[r];
                }
            }
#pragma unroll
            for (int c = 0; c < CPW; c++) {
                const float attn_col = warp_reduce_sum<warp_size>(attn_partial[c]);
                if (lane == 0) {
                    attn_data[(t0 + tt) * S_v * H + col0 + warp * CPW + c] = attn_col * scale;
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CPW; c++) {
        const int col = col0 + warp * CPW + c;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            state[col * S_v + r * warp_size + lane] = s_shard[c][r];
        }
    }
}

'''

KERNEL_COLS = r'''
// Layout 6: L lanes a column, each holding S_v / L of its rows (row part + L*j) in registers, so a
// column's dot products are mostly in a lane (four accumulators) and its reductions take log2(L)
// shuffles, not 5. A warp holds 32 / L columns, a block NW warps. The sums run in another order than
// the kernel's: the results differ from its by rounding.
template <int S_v, int L, int NW, int TT>
__global__ void __launch_bounds__(32 * NW, 2)
gated_delta_net_cols_cuda(const float * q, const float * k, const float * v, const float * g,
                          const float * beta, const float * curr_state, float * dst, float * state_out,
                          int64_t H, int64_t n_tokens, int64_t n_seqs,
                          int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
                          int64_t sb1, int64_t sb2, int64_t sb3,
                          const uint3 neqk1_magic, const uint3 rq3_magic, float scale) {
    constexpr int warp_size = 32;
    constexpr int R         = S_v / L;            // rows a lane holds
    constexpr int CPW       = warp_size / L;      // columns a warp
    constexpr int COLS      = NW * CPW;           // columns a block
    constexpr int THREADS   = NW * warp_size;
    static_assert(R % 4 == 0, "four accumulators a lane");
    static_assert(TT * S_v % THREADS == 0, "a tile of q and k splits evenly over the block");

    __shared__ float sq[TT][S_v];
    __shared__ float sk[TT][S_v];
    __shared__ float sv[TT][COLS];
    __shared__ float sg[TT];
    __shared__ float sb[TT];

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      warp     = threadIdx.y;
    const int      tid      = warp * warp_size + lane;
    const int      part     = lane % L;
    const int      cw       = warp * CPW + lane / L;     // the lane's column in the block
    const int      col      = blockIdx.z * COLS + cw;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;
    float *       attn_data        = dst + (sequence * n_tokens * H + h_idx) * S_v;
    const int64_t state_offset     = (sequence * H + h_idx) * S_v * S_v;
    float *       state            = (state_out ? state_out : dst + attn_score_elems) + state_offset;
    const float * cs               = curr_state + state_offset;

    float s[R];
#pragma unroll
    for (int j = 0; j < R; j++) {
        s[j] = cs[col * S_v + part + L * j];
    }

    constexpr int PER   = TT * S_v / THREADS;
    constexpr int PER_V = (TT * COLS + THREADS - 1) / THREADS;
    float rq[PER], rk[PER], rv[PER_V], rg = 0.0f, rb = 0.0f;
    auto fetch = [&](int64_t t0) {
        const int nt = (int) min((int64_t) TT, n_tokens - t0);
#pragma unroll
        for (int j = 0; j < PER; j++) {
            const int idx = tid + j * THREADS;
            if (idx / S_v < nt) {
                const int64_t off = iq3 * sq3 + (t0 + idx / S_v) * sq2 + iq1 * sq1 + idx % S_v;
                rq[j] = q[off];
                rk[j] = k[off];
            }
        }
#pragma unroll
        for (int j = 0; j < PER_V; j++) {
            const int idx = tid + j * THREADS;
            if (idx < TT * COLS && idx / COLS < nt) {
                rv[j] = v[sequence * sv3 + (t0 + idx / COLS) * sv2 + h_idx * sv1 + blockIdx.z * COLS + idx % COLS];
            }
        }
        if (tid < nt) {
            const int64_t off = sequence * sb3 + (t0 + tid) * sb2 + h_idx * sb1;
            rg = g[off];
            rb = beta[off];
        }
    };
    auto stash = [&](int nt) {
#pragma unroll
        for (int j = 0; j < PER; j++) {
            const int idx = tid + j * THREADS;
            if (idx / S_v < nt) {
                sq[idx / S_v][idx % S_v] = rq[j];
                sk[idx / S_v][idx % S_v] = rk[j];
            }
        }
#pragma unroll
        for (int j = 0; j < PER_V; j++) {
            const int idx = tid + j * THREADS;
            if (idx < TT * COLS && idx / COLS < nt) {
                sv[idx / COLS][idx % COLS] = rv[j];
            }
        }
        if (tid < nt) {
            sg[tid] = rg;
            sb[tid] = rb;
        }
    };

    fetch(0);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += TT) {
        const int nt = (int) min((int64_t) TT, n_tokens - t0);
        __syncthreads();
        stash(nt);
        __syncthreads();
        if (t0 + TT < n_tokens) {
            fetch(t0 + TT);
        }
        for (int tt = 0; tt < nt; tt++) {
            const float g_val    = expf(sg[tt]);
            const float beta_val = sb[tt];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int j = 0; j < R; j += 4) {
                a0 += s[j + 0] * sk[tt][part + L * (j + 0)];
                a1 += s[j + 1] * sk[tt][part + L * (j + 1)];
                a2 += s[j + 2] * sk[tt][part + L * (j + 2)];
                a3 += s[j + 3] * sk[tt][part + L * (j + 3)];
            }
            float kv = (a0 + a1) + (a2 + a3);
#pragma unroll
            for (int o = L / 2; o > 0; o /= 2) {
                kv += __shfl_xor_sync(0xffffffff, kv, o, warp_size);
            }
            const float delta = (sv[tt][cw] - g_val * kv) * beta_val;
            a0 = a1 = a2 = a3 = 0.0f;
#pragma unroll
            for (int j = 0; j < R; j += 4) {
                s[j + 0] = g_val * s[j + 0] + sk[tt][part + L * (j + 0)] * delta;
                s[j + 1] = g_val * s[j + 1] + sk[tt][part + L * (j + 1)] * delta;
                s[j + 2] = g_val * s[j + 2] + sk[tt][part + L * (j + 2)] * delta;
                s[j + 3] = g_val * s[j + 3] + sk[tt][part + L * (j + 3)] * delta;
                a0 += s[j + 0] * sq[tt][part + L * (j + 0)];
                a1 += s[j + 1] * sq[tt][part + L * (j + 1)];
                a2 += s[j + 2] * sq[tt][part + L * (j + 2)];
                a3 += s[j + 3] * sq[tt][part + L * (j + 3)];
            }
            float attn = (a0 + a1) + (a2 + a3);
#pragma unroll
            for (int o = L / 2; o > 0; o /= 2) {
                attn += __shfl_xor_sync(0xffffffff, attn, o, warp_size);
            }
            if (part == 0) {
                attn_data[(t0 + tt) * S_v * H + col] = attn * scale;
            }
        }
    }

#pragma unroll
    for (int j = 0; j < R; j++) {
        state[col * S_v + part + L * j] = s[j];
    }
}

'''

edit('''template <bool KDA>
static void launch_gated_delta_net(''', KERNEL + KERNEL_COLS + '''template <bool KDA>
static void launch_gated_delta_net(''')

edit('''    if (kda) {
        launch_gated_delta_net<true>(''', '''    const int tiles = ggml_get_op_params_i32(dst, 1);
    if (!kda && S_v == 128 && (tiles == 6 || tiles == 7) &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == 32) {
        // 6: 4 lanes a column, 8 columns a warp, 4 warps a block (32 columns);
        // 7: 8 lanes a column, 4 columns a warp, 4 warps a block (16 columns).
        const uint3 m1 = init_fastdiv_values(neqk1);
        const uint3 m3 = init_fastdiv_values(rq3);
        if (tiles == 6) {
            gated_delta_net_cols_cuda<128, 4, 4, 32><<<dim3(H, n_seqs, 128 / 32), dim3(32, 4, 1), 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out, H, n_tokens, n_seqs,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, m1, m3, scale);
        } else {
            gated_delta_net_cols_cuda<128, 8, 4, 32><<<dim3(H, n_seqs, 128 / 16), dim3(32, 4, 1), 0, stream>>>(
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out, H, n_tokens, n_seqs,
                sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, m1, m3, scale);
        }
        return;
    }
    if (!kda && S_v == 128 && tiles >= 1 && tiles <= 5 &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == 32) {
        // Warps a block x columns a warp: 1 is 8 x 2, the default; 2-5 are
        // other layouts, for measuring.
        const uint3 m1 = init_fastdiv_values(neqk1);
        const uint3 m3 = init_fastdiv_values(rq3);
#define JANIS_GDN_TILED(NW, CPW)                                                                      \\
        gated_delta_net_tiled_cuda<128, NW, CPW, 32><<<dim3(H, n_seqs, 128 / ((NW) * (CPW))),        \\
            dim3(32, NW, 1), 0, stream>>>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out, H, n_tokens, \\
            n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, m1, m3, scale)
        switch (tiles) {
            case 1: JANIS_GDN_TILED(8, 2); break;
            case 2: JANIS_GDN_TILED(4, 1); break;
            case 3: JANIS_GDN_TILED(16, 1); break;
            case 4: JANIS_GDN_TILED(4, 4); break;
            case 5: JANIS_GDN_TILED(8, 4); break;
        }
#undef JANIS_GDN_TILED
        return;
    }
    if (kda) {
        launch_gated_delta_net<true>(''')
p.write_text(s)
print("gdn-tiles: patched", p)
