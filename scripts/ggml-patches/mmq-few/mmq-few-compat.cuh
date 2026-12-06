#pragma once
// memdoorllm: what upstream's few-row MMQ (mmq-few.cu, PR #31533) takes from a newer common.cuh than b8640's. PDL (launching
// a kernel before the one before it ends) is not in b8640: its wait and trigger are no-ops and kernels launch plainly.

#include "common.cuh"

#include <utility>

#define GGML_CUDA_RESTRICT __restrict__

static __device__ __forceinline__ void ggml_cuda_syncwarp() {
    __syncwarp();
}

static __device__ __forceinline__ void ggml_cuda_pdl_sync() {}

static __device__ __forceinline__ void ggml_cuda_pdl_lc() {}

static __device__ __forceinline__ void ggml_cuda_prefetch_l2(const void * p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

struct ggml_cuda_kernel_launch_params {
    dim3 block_nums;
    dim3 block_dims;
    size_t shmem;
    cudaStream_t stream;

    ggml_cuda_kernel_launch_params(const dim3 & block_nums_, const dim3 & block_dims_, const size_t shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem(shmem_), stream(stream_) {}
    ggml_cuda_kernel_launch_params(const dim3 & block_nums_, const dim3 & block_dims_, const int shmem_, const cudaStream_t stream_)
        : block_nums(block_nums_), block_dims(block_dims_), shmem((size_t) shmem_), stream(stream_) {}
};

template <typename Kernel, typename... Args>
static __inline__ void ggml_cuda_kernel_launch(Kernel kernel, const ggml_cuda_kernel_launch_params & launch_params, Args &&... args) {
    kernel<<<launch_params.block_nums, launch_params.block_dims, launch_params.shmem, launch_params.stream>>>(std::forward<Args>(args)...);
    CUDA_CHECK(cudaGetLastError());
}
