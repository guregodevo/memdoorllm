#!/usr/bin/env python3
"""mmq-few.py LLAMA_SRC_DIR: upstream llama.cpp's few-row MMQ (PR #31533, merged 2026-11-12 as 0fb8f1577, MIT) on
b8640, with a Q4_1 decoder: the int8 MMA mat-mul for 2-24 src1 columns. MMQ at those sizes has too few 128-row
tiles, so stream-k splits K and a fix-up kernel adds the parts back; this kernel reads each weight row once, its
4 warps split K, and warp 0 adds their sums in a fixed order (no fix-up, deterministic). Upstream: a pass of
Qwen3.8-27B Q4_K_M on an RTX 5090 1.07x faster at 18-24 columns. memdoorllm's MLX 4-bit weights are Q4_1, which
upstream does not decode: mmq_few_vec_dot_q4_1 does (d*sum(q*y) on the MMA plus m*sum(y), the Q4_K path's DS4
sums). Files in mmq-few/: the kernel (upstream's, Q4_1 added), mmq-few-compat.cuh (what b8640 lacks: no PDL,
plain launches), the src1 quantizer (upstream's quantize.cu hunk). Off unless MEMDOORLLM_MMQ_FEW=1 or memdoorllm
turns it on (memdoorllm_mmq_few_set: defaults.go, the delta net architecture on CUDA).
Idempotent."""
import pathlib, shutil, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
here = pathlib.Path(__file__).resolve().parent / "mmq-few"
MARK = "memdoorllm_mmq_few"

cu = src / "ggml-cuda.cu"
s = cu.read_text()
if MARK in s:
    sys.exit(0)

def edit(path, old, new):
    t = path.read_text()
    if t.count(old) != 1:
        sys.exit(f"mmq-few: not found once in {path.name}: {old[:80]!r}")
    path.write_text(t.replace(old, new))

for f in ("mmq-few.cu", "mmq-few.cuh", "mmq-few-compat.cuh"):
    shutil.copy(here / f, src / f)

edit(src / "cp-async.cuh", "static __device__ __forceinline__ void cp_async_wait_all() {", '''// Commits the copies issued since the last commit as one group (memdoorllm: from upstream, few-row MMQ).
static __device__ __forceinline__ void cp_async_commit_group() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.commit_group;");
#else
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

// Makes each thread wait until at most n of its copy groups are pending.
template <int n>
static __device__ __forceinline__ void cp_async_wait_group() {
#ifdef CP_ASYNC_AVAILABLE
    asm volatile("cp.async.wait_group %0;" : : "n"(n));
#else
    NO_DEVICE_CODE;
#endif // CP_ASYNC_AVAILABLE
}

static __device__ __forceinline__ void cp_async_wait_all() {''')

edit(src / "quantize.cuh", "void quantize_mmq_q8_1_cuda(", '''// src1 of the few-row MMQ in the layout of the MMA fragments (memdoorllm: from upstream). Per channel, 256 values and group of
// MMQ_FEW_NCOLS columns: qs int4[4][32], [j][lane] the B fragments of sub-blocks 2j and 2j+1 of lane (g, t); ds int4[4][4],
// [t][j] d (D4, float) or (d, sum) (DS4, half2) of the columns 2t and 2t+1 for sub-block 2j, then 2j+1.
static constexpr int MMQ_FEW_NCOLS     = 8; // src1 columns per column group
static constexpr int MMQ_FEW_Q8_1_INT4 = 4*WARP_SIZE + 4*4; // int4 per 256 values and column group

void quantize_mmq_few_q8_1_cuda(
        const float * x, void * vy, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_q8_1_cuda(''')

q = src / "quantize.cu"
edit(q, '#include "quantize.cuh"\n', '#include "quantize.cuh"\n#include "mmq-few-compat.cuh"\n')
q.write_text(q.read_text() + "\n// memdoorllm: upstream's few-row MMQ src1 quantizer (PR #31533).\n" + (here / "quantize-few.inc").read_text())

edit(cu, '#include "ggml-cuda/mmq.cuh"\n', '#include "ggml-cuda/mmq.cuh"\n#include "ggml-cuda/mmq-few.cuh"\n')
edit(cu, "static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {", '''// memdoorllm: few-row MMQ for 2-24 src1 columns where its gate takes the type and shape, when MEMDOORLLM_MMQ_FEW=1 (or
// the old JANIS_MMQ_FEW=1) or memdoorllm turns it on for a model measured with it (defaults.go); off otherwise.
// -1 until read from the environment; memdoorllm_mmq_few_set changes it (a test's two arms in one process).
static int memdoorllm_mmq_few = -1;

static bool memdoorllm_mmq_few_on() {
    if (memdoorllm_mmq_few < 0) {
        const char * v = getenv("MEMDOORLLM_MMQ_FEW");
        if (v == nullptr || v[0] == 0) v = getenv("JANIS_MMQ_FEW");
        memdoorllm_mmq_few = v != nullptr && v[0] != 0 && !(v[0] == '0' && v[1] == 0) ? 1 : 0;
    }
    return memdoorllm_mmq_few == 1;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {''')
edit(cu, '''    } else if (!split && use_mul_mat_vec_q) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);''', '''    } else if (!split && use_mul_mat_q && memdoorllm_mmq_few_on() && ggml_cuda_should_use_mmq_few(src0, src1, cc)) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, dst);
    } else if (!split && use_mul_mat_vec_q) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);''')

s = cu.read_text()
s += '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_mmq_few_v1(void) { return 1; } // memdoorllm: mmq-few
// memdoorllm_mmq_few_set turns few-row MMQ on (1) or off (0) and returns what it was.
extern "C" __attribute__((visibility("default"))) int memdoorllm_mmq_few_set(int on) {
    const int was = memdoorllm_mmq_few_on() ? 1 : 0;
    memdoorllm_mmq_few = on ? 1 : 0;
    return was;
}
'''
cu.write_text(s)
print("mmq-few: patched", src)
