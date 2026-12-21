#!/usr/bin/env python3
"""peer-pull.py LLAMA_SRC_DIR: ggml-cuda exports memdoorllm_pull_v1(backend, event, dst, src), which makes
backend's stream wait for event and then copies src, on another GPU, into dst on its own stream. ggml's copy
across devices (cpy_tensor_async) runs on the source's stream behind all its queued work, and makes the
destination's stream wait for it there: a model split over two GPUs with two row groups (MEMDOORLLM_ROW_GROUPS)
copied one group's drawn tokens to the first GPU behind the other group's step, and the first GPU waited for
both, so the groups ran one after the other. Pulled behind an event recorded after the group's own last graph,
the first GPU waits for that group's step alone. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/ggml-cuda.cu"
s = p.read_text()
MARK = "// memdoorllm: peer-pull"
if MARK in s:
    sys.exit(0)
for need in ("struct ggml_backend_cuda_buffer_context {", "static int ggml_cuda_get_physical_device(int device)"):
    if need not in s:
        sys.exit("peer-pull: ggml-cuda.cu has no " + need)

p.write_text(s + "\n" + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_pull_v1(ggml_backend_t backend, ggml_backend_event_t event,
        struct ggml_tensor * dst, const struct ggml_tensor * src) {
    if (!ggml_backend_is_cuda(backend)) {
        return 0;
    }
    ggml_backend_buffer_t bs = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t bd = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (bs == nullptr || bd == nullptr || !ggml_backend_buffer_is_cuda(bs) || !ggml_backend_buffer_is_cuda(bd)) {
        return 0;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    const int sdev = ((ggml_backend_cuda_buffer_context *) bs->context)->device;
    const int ddev = ((ggml_backend_cuda_buffer_context *) bd->context)->device;
    if (ddev != ctx->device) {
        return 0;
    }
    ggml_cuda_set_device(ctx->device);
    if (event != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), (cudaEvent_t) event->context, 0));
    }
    const int sp = ggml_cuda_get_physical_device(sdev), dp = ggml_cuda_get_physical_device(ddev);
    if (sp == dp) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx->stream()));
    } else {
        CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dp, src->data, sp, ggml_nbytes(dst), ctx->stream()));
    }
    return 1;
}
''')
