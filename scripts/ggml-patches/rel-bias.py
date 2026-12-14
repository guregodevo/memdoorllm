#!/usr/bin/env python3
"""rel-bias.py LLAMA_SRC_DIR: Inkling 2's relative bias table in one kernel. A decode step's attention makes each
row's bias at each distance less its sink logit as ggml_mul_mat(projS, ggml_concat(rel, sinks, 0)) (sinkBias,
ggml/relrows.go): projS ne (17, 1025) f32, rel ne (16, H*B), sinks ne (1, H*B). That was a concat, a cuBLAS TF32
GEMM and, at 12 rows, its split-K reduce: 3 launches and 6.6 us a layer visit, 48 visits a step of Inkling 2 Mini
(RTX 5090, 2026-12-14). Here a CONCAT along dim 0 whose only reader is that MUL_MAT is one kernel: a block takes
256 rows and 8 columns, a thread keeps its 17 values of the projection in registers, the sum is in f32. Up to 576
columns, 24 rows of 24 heads: at 40 rows cuBLAS does not split and is faster, and a prompt's read keeps it too.
MEMDOORLLM_GGML_REL_BIAS=0 leaves the three. Finding 315. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/fusion.cu"
s = p.read_text()
MARK = "// memdoorllm: rel-bias"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"rel-bias: not found once in fusion.cu: {old[:80]!r}")
    s = s.replace(old, new)

FUSION = MARK + r'''
#define MEMDOORLLM_REL_BIAS_MAXK 32
// past 24 rows of 24 heads cuBLAS does not split the sum, and its one GEMM is faster (40 rows: 1,783 -> 1,773 tok/s)
#define MEMDOORLLM_REL_BIAS_MAXJ 576

// dst ne (R, J): dst[j*R + n] = sum_k P[n*K + k] * c[k, j], where column j of c is a's ne0 values then b's.
// A block takes 256 rows n and MEMDOORLLM_REL_BIAS_COLS columns j: a thread keeps its row of P in registers.
#define MEMDOORLLM_REL_BIAS_COLS 8
static __global__ void memdoorllm_rel_bias_f32(const float * __restrict__ P, const char * __restrict__ a,
        const char * __restrict__ b, float * __restrict__ dst, const int R, const int J, const int K, const int ka,
        const int64_t a_nb1, const int64_t b_nb1) {
    __shared__ float c[MEMDOORLLM_REL_BIAS_COLS][MEMDOORLLM_REL_BIAS_MAXK];
    const int j0 = blockIdx.y*MEMDOORLLM_REL_BIAS_COLS;
    for (int t = threadIdx.x; t < MEMDOORLLM_REL_BIAS_COLS*K; t += blockDim.x) {
        const int jj = t / K, k = t % K, j = j0 + jj;
        if (j < J) {
            c[jj][k] = k < ka ? ((const float *) (a + j*a_nb1))[k] : ((const float *) (b + j*b_nb1))[k - ka];
        }
    }
    __syncthreads();
    const int n = blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= R) {
        return;
    }
    float p[MEMDOORLLM_REL_BIAS_MAXK];
#pragma unroll
    for (int k = 0; k < MEMDOORLLM_REL_BIAS_MAXK; ++k) {
        p[k] = k < K ? P[(int64_t) n*K + k] : 0.0f;
    }
#pragma unroll
    for (int jj = 0; jj < MEMDOORLLM_REL_BIAS_COLS; ++jj) {
        const int j = j0 + jj;
        if (j >= J) {
            break;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < MEMDOORLLM_REL_BIAS_MAXK; ++k) {
            if (k < K) {
                sum += p[k]*c[jj][k];
            }
        }
        dst[(int64_t) j*R + n] = sum;
    }
}

static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = getenv("MEMDOORLLM_GGML_REL_BIAS") == nullptr || strcmp(getenv("MEMDOORLLM_GGML_REL_BIAS"), "0") != 0;
    if (!on || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * cat = cgraph->nodes[i];
    ggml_tensor *       mm  = cgraph->nodes[i + 1];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 || mm->op != GGML_OP_MUL_MAT || mm->src[1] != cat) {
        return 0;
    }
    const ggml_tensor * a = cat->src[0];
    const ggml_tensor * b = cat->src[1];
    const ggml_tensor * P = mm->src[0];
    const int K = (int) cat->ne[0];
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || P->type != GGML_TYPE_F32 || cat->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || K > MEMDOORLLM_REL_BIAS_MAXK || cat->ne[1] > MEMDOORLLM_REL_BIAS_MAXJ ||
        a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) || a->ne[1] != cat->ne[1] || b->ne[1] != cat->ne[1] ||
        ggml_nrows(cat) != cat->ne[1] || ggml_nrows(a) != a->ne[1] || ggml_nrows(b) != b->ne[1] ||
        !ggml_is_contiguous(P) || ggml_nrows(P) != P->ne[1] || P->ne[0] != K ||
        !ggml_is_contiguous(mm) || mm->ne[0] != P->ne[1] || mm->ne[1] != cat->ne[1] || ggml_nrows(mm) != mm->ne[1]) {
        return 0;
    }
    const ggml_op ops[2] = { GGML_OP_CONCAT, GGML_OP_MUL_MAT };
    const int     out    = i + 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, 2, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &out, 1)) {
        return 0;
    }
    const int  R = (int) P->ne[1];
    const int  J = (int) cat->ne[1];
    const dim3 grid((R + 255)/256, (J + MEMDOORLLM_REL_BIAS_COLS - 1)/MEMDOORLLM_REL_BIAS_COLS, 1);
    memdoorllm_rel_bias_f32<<<grid, 256, 0, cuda_ctx->stream()>>>((const float *) P->data, (const char *) a->data,
        (const char *) b->data, (float *) mm->data, R, J, K, (int) a->ne[0], (int64_t) a->nb[1], (int64_t) b->nb[1]);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

'''

edit("static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {",
     FUSION + "static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {")
edit("""        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }""", """        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i)) { """ + MARK + """
                return n;
            }
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }""")
p.write_text(s)
print(f"rel-bias: patched {p}")
