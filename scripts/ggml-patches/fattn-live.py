#!/usr/bin/env python3
"""fattn-live.py LLAMA_SRC_DIR: ggml-cuda's flash attention with one query a sequence and an indexed bias
skips the blocks of keys its mask hides, when the node's op_params[15] is MEMDOORLLM_FATTN_LIVE. One warp a
sequence reads the sequence's mask row: one past its last visible column, and a bit a block of 32 columns
masked whole. The tile and vec kernels end their loop at the first and skip an iteration whose blocks are
all masked. ggml-cuda bounds the loop by KV_max already, which it fills from the mask only for keys a
multiple of 256 and a bias that is not indexed, and only from the end: a ring's visible columns are a band
that wraps. A decode step of Inkling 2 Mini over 40 rows read its rings of 672 slots whole, 110 MB a call
at 88 us, 40 calls a step, with 100 to 612 of the slots holding a key (RTX 5090, 2026-12-11). The columns
skipped are masked with -inf and add exp(-inf) = 0 to every sum: the result's bits are the ones before.
Idempotent."""
import pathlib, sys

root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "// memdoorllm: fattn-live"
if MARK in (root / "fattn-common.cuh").read_text():
    sys.exit(0)

def patch(name, edits):
    p = root / name
    s = p.read_text()
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit(f"fattn-live: {name}: not found once: {old[:80]!r}")
        s = s.replace(old, new)
    p.write_text(s)

SCAN = "template <int ncols1>\n__launch_bounds__(FATTN_KQ_STRIDE/2, 1)\nstatic __global__ void flash_attn_mask_to_KV_max("

KERNEL = MARK + r'''
#define MEMDOORLLM_FATTN_LIVE 0x4c495645
// A sequence's words of block bits: a bit a block of 32 columns, 32 blocks a word.
#define MEMDOORLLM_FATTN_LIVE_WORDS(n_kv) (((n_kv) + 1023) / 1024)

// Whether the columns k0..k0+n-1 lie in blocks masked whole; false with no bits.
static __device__ __forceinline__ bool memdoorllm_fattn_masked(const int * bits, const int k0, const int n) {
    if (bits == nullptr) {
        return false;
    }
    for (int b = k0 / 32; b < (k0 + n + 31) / 32; ++b) {
        if (!((bits[b >> 5] >> (b & 31)) & 1)) {
            return false;
        }
    }
    return true;
}

// One warp a sequence. KV_max[sequence] is -(last + 1), last one past the sequence's last column that is
// not -inf: negative says the bits follow. After the n_seq bounds, n_words words a sequence: bit b of word
// w is set when the columns of block 32*w + b are all -inf, or past the mask's end.
static __global__ void memdoorllm_mask_to_KV_live(
        const half * mask_ptr, int * KV_max_ptr, const int n_kv, const int64_t s33, const int ne33, const int n_seq, const int n_words) {
    const half * GGML_CUDA_RESTRICT mask   = mask_ptr + (blockIdx.x % ne33) * s33;
    int        * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;
    ggml_cuda_pdl_sync();
    int last = 0;
    for (int w = 0; w < n_words; ++w) {
        const int k0     = (w * WARP_SIZE + threadIdx.x) * 32;
        int       masked = 1;
        for (int k = k0; k < min(k0 + 32, n_kv); ++k) {
            if (!isinf(__half2float(mask[k]))) {
                masked = 0;
                last   = k + 1;
            }
        }
        unsigned int bits = masked ? 1u << threadIdx.x : 0u;
#pragma unroll
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
            bits |= __shfl_xor_sync(0xffffffff, bits, o, WARP_SIZE);
        }
        if (threadIdx.x == 0) {
            KV_max[n_seq + blockIdx.x * n_words + w] = (int) bits;
        }
    }
#pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
        last = max(last, __shfl_xor_sync(0xffffffff, last, o, WARP_SIZE));
    }
    if (threadIdx.x == 0) {
        KV_max[blockIdx.x] = -(last + 1);
    }
}

'''

LAUNCH = '''    ''' + MARK + '''
    // One query a sequence, a mask row a sequence, an indexed bias (the tile and vec kernels): the blocks of
    // columns each sequence's mask hides are skipped.
    if (!scan_mask && bias_indexed && !use_sparse && !kv_rows && mask && ggml_get_op_params_i32(KQV, 15) == MEMDOORLLM_FATTN_LIVE &&
            WARP_SIZE == 32 && Q->ne[1] == 1 && ntiles_x == 1 && mask->ne[0] == n_kv_cols && mask->ne[1] == 1 && mask->ne[2] == 1 &&
            (mask->ne[3] == 1 || mask->ne[3] == Q->ne[3])) {
        const int n_seq   = Q->ne[3];
        const int n_words = MEMDOORLLM_FATTN_LIVE_WORDS(n_kv_cols);
        const dim3 blocks_num_live(n_seq, 1, 1);
        const dim3 block_dim_live(WARP_SIZE, 1, 1);
        KV_max.alloc(size_t(n_seq) * (1 + n_words));
        ggml_cuda_kernel_launch_params live_params = ggml_cuda_kernel_launch_params(blocks_num_live, block_dim_live, 0, main_stream);
        ggml_cuda_kernel_launch(memdoorllm_mask_to_KV_live, live_params,
            (const half *) mask->data, KV_max.ptr, int(n_kv_cols), int64_t(mask->nb[3] / sizeof(half)), int(mask->ne[3]), n_seq, n_words);
        CUDA_CHECK(cudaGetLastError());
    }

'''

BOUND = '''
    ''' + MARK + '''
    const int * live_bits = nullptr;
    if (%sk_VKQ_max < 0) {
        k_VKQ_max = -k_VKQ_max - 1;
        live_bits = KV_max + ne03*gridDim.x + sequence*MEMDOORLLM_FATTN_LIVE_WORDS(ne11);
    }
'''

patch("fattn-common.cuh", [
    (SCAN, KERNEL + SCAN),
    ("    // K/V are shared by all slices when read through kv_rows\n",
     LAUNCH + "    // K/V are shared by all slices when read through kv_rows\n"),
])

patch("fattn-tile.cuh", [
    ('''    const int k_VKQ_max = use_sparse ? KV_max[int64_t(gridDim.x)*ne33*ne11 + list] :
        KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
''', '''    int k_VKQ_max = use_sparse ? KV_max[int64_t(gridDim.x)*ne33*ne11 + list] :
        KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;''' + BOUND % "!use_sparse && "),
    ('''        while (k_VKQ_0 <= k_VKQ_max - nbatch_fa) {
            constexpr bool oob_check = false;
''', '''        while (k_VKQ_0 <= k_VKQ_max - nbatch_fa) {
            if (memdoorllm_fattn_masked(live_bits, k_VKQ_0, nbatch_fa)) {
                k_VKQ_0 += gridDim.y*nbatch_fa;
                continue;
            }
            constexpr bool oob_check = false;
'''),
    ('''        for (int k_VKQ_0 = blockIdx.y*nbatch_fa; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nbatch_fa) {
            constexpr bool oob_check = false;
''', '''        for (int k_VKQ_0 = blockIdx.y*nbatch_fa; k_VKQ_0 < k_VKQ_max; k_VKQ_0 += gridDim.y*nbatch_fa) {
            if (memdoorllm_fattn_masked(live_bits, k_VKQ_0, nbatch_fa)) {
                continue;
            }
            constexpr bool oob_check = false;
'''),
])

patch("fattn-vec.cuh", [
    ('''    const int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
''', '''    int k_VKQ_max = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;''' + BOUND % ""),
    ('''             K += use_kv_rows ? 0 : gridDim.y*nthreads*s11, V += use_kv_rows ? 0 : gridDim.y*nthreads*s21, maskh += gridDim.y*nthreads) {
''', '''             K += use_kv_rows ? 0 : gridDim.y*nthreads*s11, V += use_kv_rows ? 0 : gridDim.y*nthreads*s21, maskh += gridDim.y*nthreads) {
        if (memdoorllm_fattn_masked(live_bits, k_VKQ_0, nthreads)) {
            continue;
        }
'''),
])

# The marker a loaded library is asked for, defined once (the header is included by every kernel's file).
c = root / "fattn.cu"
c.write_text(c.read_text() + "\n" + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_fattn_live_v1(void) {
    return 1;
}
''')
