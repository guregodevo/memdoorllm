#!/usr/bin/env python3
"""jit.py LLAMA_SRC_DIR: ggml-cuda runs kernels compiled while memdoorllm runs, as vLLM runs its CuTe DSL and Triton
kernels: CUDA source compiled by NVRTC for the device's own architecture, once for each compile key (the model's
shapes as constants, so loops unroll and weights stay in registers), the image cached on disk by memdoorllm (ggml/jit.go).

The library exports
  memdoorllm_jit_v1()                       the marker
  memdoorllm_jit_arch()                     the current device's compute capability, major*10+minor (120 on an RTX 5090)
  memdoorllm_jit_nvrtc_version()            NVRTC's major*1000+minor*10, 0 without NVRTC (it is dlopened, not linked)
  memdoorllm_jit_compile(src, name, opts, n, &image, &size, log, logcap)
                                            a CUBIN for the device's architecture; the image is freed by memdoorllm_jit_free
  memdoorllm_jit_load(image, size, name)    a kernel id >= 0 for a CUBIN's extern "C" kernel, < 0 on an error

and runs a kernel as the node GGML_OP_TOP_K with op_params[1] = 13 (the modes before it: 1, 2, 5-12 earlier patches):
  op_params[2] the kernel id, [3..5] the grid, [6..7] the block's x and y, [8] dynamic shared bytes, [9] flags (bit 0:
  no PDL), [10..15] six int32 parameters (floats by their bits). The kernel takes one argument by value,
  struct memdoorllm_jit_args (below; ggml/jit.go's prelude declares the same): the ten sources' data, the node's, and
  their ne and nb (index 10 the node's). It is launched on ggml's stream, in the step's CUDA graph when ggml records
  one, with programmatic dependent launch as ggml's own kernels are (zz-pdl.py): the kernel waits for the one before
  it (griddepcontrol.wait) before it reads what that one wrote, and may read weights before it waits.

An unpatched library has no marker and memdoorllm keeps the graph it had; the CPU never sees mode 13. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: jit"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"jit: not found once: {old[:80]!r}")
    s = s.replace(old, new)

CODE = MARK + r'''
#include <cuda.h>
#include <dlfcn.h>
#include <mutex>
#include <vector>
#include <cstring>
#include <cstdlib>

struct memdoorllm_jit_args {
    const char * src[10];
    char *       dst;
    int64_t      ne[11][4];
    int64_t      nb[11][4];
    int32_t      p[6];
};

// NVRTC by dlopen: a library without the toolkit still loads; compiling then fails and memdoorllm keeps its graph.
typedef struct _nvrtcProgram * memdoorllm_nvrtc_prog;
struct memdoorllm_nvrtc_api {
    bool ok = false;
    int (*create)(memdoorllm_nvrtc_prog *, const char *, const char *, int, const char * const *, const char * const *);
    int (*compile)(memdoorllm_nvrtc_prog, int, const char * const *);
    int (*log_size)(memdoorllm_nvrtc_prog, size_t *);
    int (*log)(memdoorllm_nvrtc_prog, char *);
    int (*cubin_size)(memdoorllm_nvrtc_prog, size_t *);
    int (*cubin)(memdoorllm_nvrtc_prog, char *);
    int (*destroy)(memdoorllm_nvrtc_prog *);
    int (*version)(int *, int *);
};

static memdoorllm_nvrtc_api & memdoorllm_nvrtc() {
    static memdoorllm_nvrtc_api api;
    static std::once_flag once;
    std::call_once(once, [] {
        const char * names[] = {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12",
                                "/usr/local/cuda/lib64/libnvrtc.so", "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
                                "/usr/local/cuda/targets/sbsa-linux/lib/libnvrtc.so", nullptr};
        void * h = nullptr;
        if (const char * e = getenv("MEMDOORLLM_NVRTC")) {
            h = dlopen(e, RTLD_NOW | RTLD_LOCAL);
        }
        for (int i = 0; h == nullptr && names[i] != nullptr; i++) {
            h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        }
        if (h == nullptr) {
            return;
        }
        api.create     = (decltype(api.create)) dlsym(h, "nvrtcCreateProgram");
        api.compile    = (decltype(api.compile)) dlsym(h, "nvrtcCompileProgram");
        api.log_size   = (decltype(api.log_size)) dlsym(h, "nvrtcGetProgramLogSize");
        api.log        = (decltype(api.log)) dlsym(h, "nvrtcGetProgramLog");
        api.cubin_size = (decltype(api.cubin_size)) dlsym(h, "nvrtcGetCUBINSize");
        api.cubin      = (decltype(api.cubin)) dlsym(h, "nvrtcGetCUBIN");
        api.destroy    = (decltype(api.destroy)) dlsym(h, "nvrtcDestroyProgram");
        api.version    = (decltype(api.version)) dlsym(h, "nvrtcVersion");
        api.ok = api.create && api.compile && api.log_size && api.log && api.cubin_size && api.cubin && api.destroy && api.version;
    });
    return api;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_jit_v1(void) { return 1; }

extern "C" __attribute__((visibility("default"))) int memdoorllm_jit_arch(void) {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        return 0;
    }
    return major * 10 + minor;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_jit_nvrtc_version(void) {
    memdoorllm_nvrtc_api & api = memdoorllm_nvrtc();
    int major = 0, minor = 0;
    if (!api.ok || api.version(&major, &minor) != 0) {
        return 0;
    }
    return major * 1000 + minor * 10;
}

static void memdoorllm_jit_put_log(char * log, size_t cap, const char * msg) {
    if (log != nullptr && cap > 0) {
        strncpy(log, msg, cap - 1);
        log[cap - 1] = 0;
    }
}

// memdoorllm_jit_compile compiles src for the current device's architecture (opts add to
// --gpu-architecture=sm_XY): 0 and a malloc'd CUBIN, or an error with NVRTC's log in log.
extern "C" __attribute__((visibility("default"))) int memdoorllm_jit_compile(const char * src, const char * name,
        const char * const * opts, int nopts, void ** image, size_t * size, char * log, size_t logcap) {
    memdoorllm_nvrtc_api & api = memdoorllm_nvrtc();
    if (!api.ok) {
        memdoorllm_jit_put_log(log, logcap, "NVRTC not found (libnvrtc.so; MEMDOORLLM_NVRTC names it)");
        return -1;
    }
    const int arch = memdoorllm_jit_arch();
    if (arch == 0) {
        memdoorllm_jit_put_log(log, logcap, "no CUDA device");
        return -2;
    }
    char archopt[64];
    // sm_XYa: the architecture's own instructions (block-scaled MMA, tcgen05); the image runs on that card only.
    snprintf(archopt, sizeof(archopt), "--gpu-architecture=sm_%d%s", arch, arch >= 90 ? "a" : "");
    std::vector<const char *> all;
    all.push_back(archopt);
    for (int i = 0; i < nopts; i++) {
        all.push_back(opts[i]);
    }
    memdoorllm_nvrtc_prog prog = nullptr;
    if (api.create(&prog, src, name, 0, nullptr, nullptr) != 0) {
        memdoorllm_jit_put_log(log, logcap, "nvrtcCreateProgram failed");
        return -3;
    }
    const int rc = api.compile(prog, (int) all.size(), all.data());
    size_t n = 0;
    api.log_size(prog, &n);
    if (n > 1 && log != nullptr && logcap > 0) {
        std::vector<char> buf(n);
        api.log(prog, buf.data());
        memdoorllm_jit_put_log(log, logcap, buf.data());
    } else {
        memdoorllm_jit_put_log(log, logcap, "");
    }
    if (rc != 0) {
        api.destroy(&prog);
        return -4;
    }
    size_t cs = 0;
    if (api.cubin_size(prog, &cs) != 0 || cs == 0) {
        api.destroy(&prog);
        return -5;
    }
    void * out = malloc(cs);
    if (out == nullptr || api.cubin(prog, (char *) out) != 0) {
        free(out);
        api.destroy(&prog);
        return -6;
    }
    api.destroy(&prog);
    *image = out;
    *size  = cs;
    return 0;
}

extern "C" __attribute__((visibility("default"))) void memdoorllm_jit_free(void * image) { free(image); }

struct memdoorllm_jit_kernel {
    cudaKernel_t kernel;
    CUfunction   fn;       // kernel in the device's context, resolved at load (else the first launch)
    int          smem_set; // the dynamic shared bytes allowed so far
};

static std::mutex                         memdoorllm_jit_mu;
static std::vector<memdoorllm_jit_kernel> memdoorllm_jit_kernels;

// memdoorllm_jit_load loads a CUBIN's kernel name: its id, or < 0 with the CUDA error's negated code.
extern "C" __attribute__((visibility("default"))) int memdoorllm_jit_load(const void * image, size_t size, const char * name) {
    (void) size;
    cudaLibrary_t lib = nullptr;
    cudaError_t err = cudaLibraryLoadData(&lib, image, nullptr, nullptr, 0, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return -(int) err;
    }
    cudaKernel_t k = nullptr;
    err = cudaLibraryGetKernel(&k, lib, name);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return -(int) err;
    }
    // Resolved now, in the device's primary context made current on this
    // thread: under lazy loading the first resolve loads the module, ~8 ms,
    // which at the first launch fell inside a prompt (an RTX 5090, Qwen4: 5
    // new fused kernels, 41.7 ms of four prompts). A failure here leaves it
    // to the first launch.
    CUfunction fn = nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess) {
        if (cuKernelGetFunction(&fn, (CUkernel) k) != CUDA_SUCCESS) {
            fn = nullptr;
        }
    }
    cudaGetLastError();
    std::lock_guard<std::mutex> lock(memdoorllm_jit_mu);
    memdoorllm_jit_kernels.push_back({k, fn, 48 * 1024});
    return (int) memdoorllm_jit_kernels.size() - 1;
}

static void memdoorllm_jit_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int id = ggml_get_op_params_i32(dst, 2);
    memdoorllm_jit_kernel * jk;
    {
        std::lock_guard<std::mutex> lock(memdoorllm_jit_mu);
        GGML_ASSERT(id >= 0 && id < (int) memdoorllm_jit_kernels.size());
        jk = &memdoorllm_jit_kernels[id];
    }
    memdoorllm_jit_args a;
    memset(&a, 0, sizeof(a));
    for (int i = 0; i < 11; i++) {
        const ggml_tensor * t = i < 10 ? dst->src[i] : dst;
        if (t == nullptr) {
            continue;
        }
        if (i < 10) {
            a.src[i] = (const char *) t->data;
        } else {
            a.dst = (char *) t->data;
        }
        for (int d = 0; d < 4; d++) {
            a.ne[i][d] = t->ne[d];
            a.nb[i][d] = (int64_t) t->nb[d];
        }
    }
    for (int i = 0; i < 6; i++) {
        a.p[i] = ggml_get_op_params_i32(dst, 10 + i);
    }
    const int smem  = ggml_get_op_params_i32(dst, 8);
    const int flags = ggml_get_op_params_i32(dst, 9);
    // A cudaKernel_t is resolved to the context's function at each launch,
    // and each replay of a recorded graph: the driver's function, taken
    // once here (the context ggml made current), is launched as ggml's are.
    if (jk->fn == nullptr) {
        CU_CHECK(cuKernelGetFunction(&jk->fn, (CUkernel) jk->kernel));
    }
    if (smem > jk->smem_set) {
        CU_CHECK(cuFuncSetAttribute(jk->fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
        jk->smem_set = smem;
    }
    CUlaunchConfig cfg = {};
    cfg.gridDimX       = ggml_get_op_params_i32(dst, 3);
    cfg.gridDimY       = ggml_get_op_params_i32(dst, 4);
    cfg.gridDimZ       = ggml_get_op_params_i32(dst, 5);
    cfg.blockDimX      = ggml_get_op_params_i32(dst, 6);
    cfg.blockDimY      = ggml_get_op_params_i32(dst, 7);
    cfg.blockDimZ      = 1;
    cfg.sharedMemBytes = (unsigned) smem;
    cfg.hStream        = (CUstream) ctx.stream();
    CUlaunchAttribute attr = {};
    attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = 1;
    static const bool pdl = [] {
        const char * e = getenv("GGML_CUDA_PDL");
        return e == nullptr || atoi(e) != 0;
    }();
    if (pdl && !(flags & 1) && ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_HOPPER) {
        cfg.attrs    = &attr;
        cfg.numAttrs = 1;
    }
    void * args[] = {&a};
    CU_CHECK(cuLaunchKernelEx(&cfg, jk->fn, args, nullptr));
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     CODE + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 1) == 13) {
        memdoorllm_jit_launch(ctx, dst);
        return;
    }''')
p.write_text(s)
print("jit: patched", p)
