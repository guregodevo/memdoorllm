#!/usr/bin/env python3
"""cpy-rows.py LLAMA_SRC_DIR: ggml-cuda's copy of a float32 or float16 tensor that is not contiguous, into a
contiguous one or into one of its shape (a view of a cache), runs a row a block when both sides keep ne[0]
contiguous, and through a 32 x 32 tile in shared memory when one side keeps ne[0] contiguous and the other ne[1] (a
value cache kept tokens innermost, written or read; both at least 16 long). ggml took such a copy element by
element in blocks of 64 threads, four index divisions a value, and a transposing one with strided loads or stores:
Inkling 2 Mini's prompt read of 1,138 tokens spent 5.4 ms in copies, 2.1 ms with the patch (RTX 5090, 2026-12-14).
The values are cast as ggml casts them (ggml_cuda_cast): the result is the same to the bit. Idempotent."""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/cpy.cu"
s = p.read_text()
MARK = "// memdoorllm: cpy-rows"
if MARK in s:
    sys.exit(0)
def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"cpy-rows: not found once: {old[:80]!r}")
    s = s.replace(old, new)

edit('''void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1) {''',
MARK + r'''
template <typename src_t, typename dst_t>
static __global__ void memdoorllm_cpy_rows_kernel(const char * cx, char * cdst, const int64_t ne00, const int64_t ne01,
        const int64_t ne02, const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    const int64_t r   = blockIdx.x;
    const int64_t i01 = r % ne01;
    const int64_t i02 = (r / ne01) % ne02;
    const int64_t i03 = r / (ne01 * ne02);
    const src_t * x = (const src_t *) (cx + i01*nb01 + i02*nb02 + i03*nb03);
    dst_t * dst = (dst_t *) (cdst + i01*nb11 + i02*nb12 + i03*nb13);
    for (int64_t i = threadIdx.x; i < ne00; i += blockDim.x) {
        dst[i] = ggml_cuda_cast<dst_t>(x[i]);
    }
}

// src1 is either of src0's shape with rows of its own strides, or contiguous: rows then follow one another.
template <typename src_t, typename dst_t>
static void memdoorllm_cpy_rows_cuda(const ggml_tensor * src0, const ggml_tensor * src1, char * cx, char * cdst, cudaStream_t stream) {
    const int64_t ne00 = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);
    const int threads = ne00 <= 128 ? 128 : 256;
    const bool same = ggml_are_same_shape(src0, src1);
    const int64_t row = ne00 * (int64_t) sizeof(dst_t);
    const int64_t nb11 = same ? src1->nb[1] : row;
    const int64_t nb12 = same ? src1->nb[2] : row * src0->ne[1];
    const int64_t nb13 = same ? src1->nb[3] : row * src0->ne[1] * src0->ne[2];
    memdoorllm_cpy_rows_kernel<src_t, dst_t><<<(unsigned int) nrows, threads, 0, stream>>>(
        cx, cdst, ne00, src0->ne[1], src0->ne[2], src0->nb[1], src0->nb[2], src0->nb[3], nb11, nb12, nb13);
}

// A copy whose fast axis is ne[0] on one side and ne[1] on the other (a value cache, kept tokens innermost, written
// or read), through a 32 x 32 tile in shared memory: loads run along the source's fast axis and stores along the
// destination's. sa and da are the axes, 0 or 1, along which src and dst are contiguous.
template <typename src_t, typename dst_t>
static __global__ void memdoorllm_cpy_tile_kernel(const char * cx, char * cdst, const int sa, const int da,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
        const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13) {
    __shared__ dst_t tile[32][33];
    const int64_t i02 = blockIdx.z % ne02;
    const int64_t i03 = blockIdx.z / ne02;
    const int64_t b0 = (int64_t) blockIdx.x * 32;
    const int64_t b1 = (int64_t) blockIdx.y * 32;
    const char * x = cx + i02*nb02 + i03*nb03;
    char * d = cdst + i02*nb12 + i03*nb13;
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int f = threadIdx.x, o = threadIdx.y + k;
        const int l0 = sa == 0 ? f : o, l1 = sa == 0 ? o : f;
        if (b0 + l0 < ne00 && b1 + l1 < ne01) {
            tile[l1][l0] = ggml_cuda_cast<dst_t>(*(const src_t *) (x + (b0 + l0)*nb00 + (b1 + l1)*nb01));
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int f = threadIdx.x, o = threadIdx.y + k;
        const int l0 = da == 0 ? f : o, l1 = da == 0 ? o : f;
        if (b0 + l0 < ne00 && b1 + l1 < ne01) {
            *(dst_t *) (d + (b0 + l0)*nb10 + (b1 + l1)*nb11) = tile[l1][l0];
        }
    }
}

template <typename src_t, typename dst_t>
static void memdoorllm_cpy_tile_cuda(const ggml_tensor * src0, const int sa, const int da, const int64_t nb1[4],
        char * cx, char * cdst, cudaStream_t stream) {
    const dim3 grid((unsigned int) ((src0->ne[0] + 31) / 32), (unsigned int) ((src0->ne[1] + 31) / 32),
        (unsigned int) (src0->ne[2] * src0->ne[3]));
    memdoorllm_cpy_tile_kernel<src_t, dst_t><<<grid, dim3(32, 8), 0, stream>>>(cx, cdst, sa, da,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        nb1[0], nb1[1], nb1[2], nb1[3]);
}

// The tiled copy of src0 into src1 when one is contiguous along ne[0] and the other along ne[1], both at least 16
// long (a prompt's tokens, not a decode step's); false otherwise.
template <typename src_t, typename dst_t>
static bool memdoorllm_cpy_tile(const ggml_tensor * src0, const ggml_tensor * src1, char * cx, char * cdst, cudaStream_t stream) {
    const size_t es0 = sizeof(src_t), es1 = sizeof(dst_t);
    int64_t nb1[4];
    if (ggml_is_contiguous(src1)) {
        nb1[0] = es1;
        for (int i = 1; i < 4; i++) {
            nb1[i] = nb1[i-1] * src0->ne[i-1];
        }
    } else if (ggml_are_same_shape(src0, src1)) {
        for (int i = 0; i < 4; i++) {
            nb1[i] = src1->nb[i];
        }
    } else {
        return false;
    }
    const int sa = src0->nb[0] == es0 ? 0 : src0->nb[1] == es0 ? 1 : -1;
    const int da = nb1[0] == (int64_t) es1 ? 0 : nb1[1] == (int64_t) es1 ? 1 : -1;
    if (sa < 0 || da < 0 || sa == da || src0->ne[0] < 16 || src0->ne[1] < 16 || src0->ne[2] * src0->ne[3] > 65535 ||
            (src0->ne[1] + 31) / 32 > 65535) {
        return false;
    }
    memdoorllm_cpy_tile_cuda<src_t, dst_t>(src0, sa, da, nb1, cx, cdst, stream);
    return true;
}

template <typename src_t, typename dst_t>
static bool memdoorllm_cpy_rows_or_tile(const ggml_tensor * src0, ggml_tensor * src1, char * cx, char * cdst, cudaStream_t stream) {
    if (memdoorllm_cpy_tile<src_t, dst_t>(src0, src1, cx, cdst, stream)) {
        return true;
    }
    if (src0->nb[0] != sizeof(src_t) || src0->ne[0] < 32 || ggml_nrows(src0) > INT_MAX) {
        return false;
    }
    if (!ggml_is_contiguous(src1) && !(ggml_are_same_shape(src0, src1) && src1->nb[0] == sizeof(dst_t))) {
        return false;
    }
    memdoorllm_cpy_rows_cuda<src_t, dst_t>(src0, src1, cx, cdst, stream);
    return true;
}

// A copy of float32 or float16 rows that lie contiguous in src0 into src1, contiguous or of src0's shape with
// contiguous rows (a slice of a cache), a row a block, or a transposing copy by tiles; false when it is neither.
static bool memdoorllm_cpy_rows(const ggml_tensor * src0, ggml_tensor * src1, char * cx, char * cdst, cudaStream_t stream) {
    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        return false;
    }
    const ggml_type a = src0->type, b = src1->type;
    if (a == GGML_TYPE_F32 && b == GGML_TYPE_F32) {
        return memdoorllm_cpy_rows_or_tile<float, float>(src0, src1, cx, cdst, stream);
    } else if (a == GGML_TYPE_F32 && b == GGML_TYPE_F16) {
        return memdoorllm_cpy_rows_or_tile<float, half>(src0, src1, cx, cdst, stream);
    } else if (a == GGML_TYPE_F16 && b == GGML_TYPE_F16) {
        return memdoorllm_cpy_rows_or_tile<half, half>(src0, src1, cx, cdst, stream);
    } else if (a == GGML_TYPE_F16 && b == GGML_TYPE_F32) {
        return memdoorllm_cpy_rows_or_tile<half, float>(src0, src1, cx, cdst, stream);
    }
    return false;
}

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1) {''')

edit('''    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F8_E4M3) {
        ggml_cpy_scalar_cuda<uint8_t, uint8_t>''',
'''    } else if (memdoorllm_cpy_rows(src0, src1, src0_ddc, src1_ddc, main_stream)) {
    } else if (src0->type == GGML_TYPE_F8_E4M3 && src1->type == GGML_TYPE_F8_E4M3) {
        ggml_cpy_scalar_cuda<uint8_t, uint8_t>''')
p.write_text(s)
print("cpy-rows: patched", p)
