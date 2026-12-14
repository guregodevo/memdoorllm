#!/usr/bin/env python3
"""mmq-rows-inner.py LLAMA_SRC_DIR: on CUDA an MMQ with expert ids is launched tiled with its row tiles innermost,
as ggml already launches it on ROCm: consecutive blocks read one expert's adjacent rows, and a block whose expert
has no columns sits beside blocks of the same expert, not among others. It was stream-K, one block a tile, the
expert innermost. MEMDOORLLM_MMQ_ROWS_INNER=0 keeps stream-K. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq.cuh"
s = p.read_text()
MARK = "// memdoorllm: mmq rows inner"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"mmq-rows-inner: not found once: {old[:80]!r}")
    s = s.replace(old, new)

edit("""#if defined(GGML_USE_HIP)
        // Row tiles innermost for MoE, see launch_mul_mat_q.
        const int jt = ids_dst ? blockIdx.y : blockIdx.x;
        const int it = ids_dst ? blockIdx.x : blockIdx.y;
#else
        const int jt = blockIdx.x;
        const int it = blockIdx.y;
#endif // defined(GGML_USE_HIP)""", """#if defined(GGML_USE_HIP)
        // Row tiles innermost for MoE, see launch_mul_mat_q.
        const bool rows_inner = ids_dst != nullptr;
#else
        const bool rows_inner = force_tiling && ids_dst != nullptr; """ + MARK + """
#endif // defined(GGML_USE_HIP)
        const int jt = rows_inner ? blockIdx.y : blockIdx.x;
        const int it = rows_inner ? blockIdx.x : blockIdx.y;""")

edit("""    if (has_fusion || !config.stream_k) {
        GGML_ASSERT((rows_innermost ? args.ntj : nti) <= 65535); // gridDim.y limit""", """#if !defined(GGML_USE_HIP)
    static const bool rows_inner = [] {
        const char * e = getenv("MEMDOORLLM_MMQ_ROWS_INNER");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    if (rows_inner && args.ids_dst && !has_fusion && config.stream_k && args.ntj <= 65535) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion, true>), nbytes_shared);
        mul_mat_q<type, J, fallback, prec_src1, has_fusion, true><<<dim3(nti, args.ntj, ntzw), block_dims, nbytes_shared, stream>>>
            (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr,
             args.y_scale, args.fusion.glu_op, args.fusion.glu_limit, (const float *) args.fusion.x_scale, (const float *) args.fusion.gate_scale,
             blocks_per_ne00_fd, args.nrows_x, args.ncols_dst, args.stride_row_x, args.ncols_y, args.nrows_dst,
             channel_ratio_fd, nchannels_y_fd, args.stride_channel_x, args.stride_channel_y, args.stride_channel_dst,
             sample_ratio_fd, nsamples_y_fd, args.stride_sample_x, args.stride_sample_y, args.stride_sample_dst,
             ntj_fd);
        return;
    }
#endif // !defined(GGML_USE_HIP)

    if (has_fusion || !config.stream_k) {
        GGML_ASSERT((rows_innermost ? args.ntj : nti) <= 65535); // gridDim.y limit""")
p.write_text(s)
print(f"mmq-rows-inner: patched {p}")
