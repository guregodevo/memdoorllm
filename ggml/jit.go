//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>
#include "ggml.h"

// The functions scripts/ggml-patches/jit.py exports from libggml-cuda, looked up
// once: NULL without the patch.
static void *memdoorllm_jit_sym(const char *name) {
	const char *libs[] = {"libggml-cuda.so", "libggml-cuda.so.0", NULL};
	for (int i = 0; libs[i] != NULL; i++) {
		void *h = dlopen(libs[i], RTLD_NOW | RTLD_NOLOAD);
		if (h == NULL) continue;
		void *f = dlsym(h, name);
		dlclose(h);
		if (f != NULL) return f;
	}
	return dlsym(RTLD_DEFAULT, name);
}

static int memdoorllm_jit_call_i(void *f) { return ((int (*)(void)) f)(); }

static int memdoorllm_jit_call_compile(void *f, const char *src, const char *name, const char *const *opts, int n,
		void **image, size_t *size, char *log, size_t cap) {
	return ((int (*)(const char *, const char *, const char *const *, int, void **, size_t *, char *, size_t)) f)(
		src, name, opts, n, image, size, log, cap);
}

static void memdoorllm_jit_call_free(void *f, void *image) { ((void (*)(void *)) f)(image); }

static int memdoorllm_jit_call_load(void *f, const void *image, size_t size, const char *name) {
	return ((int (*)(const void *, size_t, const char *)) f)(image, size, name);
}
*/
import "C"

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// Kernels compiled while memdoorllm runs (scripts/ggml-patches/jit.py), as
// vLLM compiles its CuTe DSL and Triton kernels: CUDA source compiled by
// NVRTC for the card in the machine, once for each compile key (the model's
// shapes as constants: loops unroll, a weight's slice stays in registers),
// the image cached on disk, then run by ggml-cuda as a node of the step's
// graph (recorded with it) and chained to its neighbours by programmatic
// dependent launch, as ggml's own kernels are.
//
// A kernel's source is a body after jitPrelude: an extern "C" __global__
// function of one argument, mdj_args, by value. Its compile key is its
// source and defines: the same key is compiled once a process and once a
// machine (the disk cache), and loaded once a process.

// jitPrelude declares what every JIT source reads: the node's argument (the
// layout of jit.py's memdoorllm_jit_args), the PDL wait and launch, and
// small helpers. NVRTC has no system headers: what a kernel needs it
// declares itself, or takes from the toolkit's include directory
// (jitIncludeDir) by name.
const jitPrelude = `
typedef long long mdj_i64;
struct mdj_args {
	const char * src[10];
	char *       dst;
	mdj_i64      ne[11][4];
	mdj_i64      nb[11][4];
	int          p[6];
};
#define MDJ_DST 10
// Before reading what the kernel before wrote; weights may be read before it.
#if __CUDA_ARCH__ >= 900
#define MDJ_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define MDJ_LAUNCH_NEXT() asm volatile("griddepcontrol.launch_dependents;" :::)
#else
#define MDJ_WAIT()
#define MDJ_LAUNCH_NEXT()
#endif
static __device__ __forceinline__ float mdj_pf(const mdj_args & a, int i) { return __int_as_float(a.p[i]); }
static __device__ __forceinline__ float mdj_warp_sum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
	return v;
}
`

// jitAPI is jit.py's exports, looked up once.
type jitAPI struct {
	arch, nvrtc   int
	compile, free unsafe.Pointer
	load          unsafe.Pointer
}

var jitSyms = sync.OnceValue(func() *jitAPI {
	sym := func(n string) unsafe.Pointer {
		cs := C.CString(n)
		defer C.free(unsafe.Pointer(cs))
		return C.memdoorllm_jit_sym(cs)
	}
	if mk := sym("memdoorllm_jit_v1"); mk == nil || C.memdoorllm_jit_call_i(mk) != 1 {
		return nil
	}
	a := &jitAPI{compile: sym("memdoorllm_jit_compile"), free: sym("memdoorllm_jit_free"), load: sym("memdoorllm_jit_load")}
	a.arch = int(C.memdoorllm_jit_call_i(sym("memdoorllm_jit_arch")))
	a.nvrtc = int(C.memdoorllm_jit_call_i(sym("memdoorllm_jit_nvrtc_version")))
	if a.compile == nil || a.free == nil || a.load == nil || a.arch == 0 || a.nvrtc == 0 {
		return nil
	}
	return a
})

// jitOff is MEMDOORLLM_GGML_JIT=0: no kernel is compiled; every JIT path
// keeps the graph it had.
func jitOff() bool { return envvar.Getenv("MEMDOORLLM_GGML_JIT") == "0" }

// JITAvailable reports whether this backend can compile and run JIT
// kernels: a device, jit.py in its library, NVRTC on the machine.
func (b *Backend) JITAvailable() bool {
	// A compiled kernel is loaded for one device: across several it is
	// launched on the wrong one (invalid resource handle, #448), so ggml's
	// kernels run there until a module is loaded a device.
	return !b.cpu && !jitOff() && len(b.devs) < 2 && jitSyms() != nil
}

// JITSource is a kernel: its body (after jitPrelude), the name of its
// extern "C" __global__ function, and its compile key's constants, each a
// #define before the body.
type JITSource struct {
	Name    string
	Body    string
	Defines map[string]int
	// Options adds NVRTC options (--use_fast_math, -lineinfo).
	Options []string
}

func (s JITSource) source() string {
	keys := make([]string, 0, len(s.Defines))
	for k := range s.Defines {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var sb strings.Builder
	for _, k := range keys {
		fmt.Fprintf(&sb, "#define %s %d\n", k, s.Defines[k])
	}
	sb.WriteString(jitPrelude)
	sb.WriteString(s.Body)
	return sb.String()
}

// JITKernel is a loaded kernel, run by Backend.JITNode.
type JITKernel struct {
	id   int32
	Name string
}

var (
	jitMu     sync.Mutex
	jitLoaded = map[string]*jitResult{}
)

type jitResult struct {
	k   *JITKernel
	err error
}

// JIT compiles (or reads from the disk cache) and loads a kernel; the same
// source and defines give the same kernel once a process. It fails without
// a device, jit.py or NVRTC, or when the source does not compile (the error
// carries NVRTC's log).
func (b *Backend) JIT(s JITSource) (*JITKernel, error) {
	if !b.JITAvailable() {
		return nil, fmt.Errorf("ggml: no JIT kernels here (a device, scripts/ggml-patches/jit.py and NVRTC are needed)")
	}
	api := jitSyms()
	key, src, opts := jitKeyed(api, s)
	jitAheadMu.Lock()
	ahead := jitAheadBusy[key]
	jitAheadMu.Unlock()
	if ahead != nil {
		<-ahead // compiling on a worker (jitCompileAhead): its image, not a second compile
	}

	jitMu.Lock()
	defer jitMu.Unlock()
	if r, ok := jitLoaded[key]; ok {
		return r.k, r.err
	}
	k, err := jitBuild(api, key, s.Name, src, opts)
	jitLoaded[key] = &jitResult{k, err}
	return k, err
}

// jitCacheDir is where compiled images are kept: MEMDOORLLM_JIT_CACHE, or
// the user's cache directory's memdoorllm/jit.
func jitCacheDir() string {
	if d := envvar.Getenv("MEMDOORLLM_JIT_CACHE"); d != "" {
		return d
	}
	d, err := os.UserCacheDir()
	if err != nil {
		return ""
	}
	return filepath.Join(d, "memdoorllm", "jit")
}

// jitIncludeDir is the CUDA toolkit's include directory, for a kernel that
// includes cuda_fp16.h or cuda_bf16.h: CUDA_HOME's, else /usr/local/cuda's.
var jitIncludeDir = sync.OnceValue(func() string {
	for _, d := range []string{os.Getenv("CUDA_HOME"), os.Getenv("CUDA_PATH"), "/usr/local/cuda"} {
		if d == "" {
			continue
		}
		inc := filepath.Join(d, "include")
		if _, err := os.Stat(filepath.Join(inc, "cuda_fp16.h")); err == nil {
			return inc
		}
	}
	return ""
})

// jitKeyed is s's cache key (the card, NVRTC, the name, the options and
// the source), its source and its NVRTC options.
func jitKeyed(api *jitAPI, s JITSource) (key, src string, opts []string) {
	src = s.source()
	opts = append([]string{"--std=c++17", "-default-device"}, s.Options...)
	if inc := jitIncludeDir(); inc != "" {
		opts = append(opts, "-I"+inc)
	}
	h := sha256.New()
	fmt.Fprintf(h, "jit v1\x00sm_%d\x00nvrtc %d\x00%s\x00%s\x00", api.arch, api.nvrtc, s.Name, strings.Join(opts, "\x00"))
	h.Write([]byte(src))
	return hex.EncodeToString(h.Sum(nil)), src, opts
}

// Compiles ahead, a JVM's background compiler threads: a site's variants
// are compiled on two workers (NVRTC seemed to run one compile at a time
// in a process: eight workers waited 270 s for a site's, and the tuner's
// timings beside them took 5 times as long) the moment the site is met,
// not one by one on the step's path. A fresh Qwen4-35B tuned 574 images,
// ~0.6 s of NVRTC each, between its steps: its first request waited past
// 7 minutes (finding 395). Loading stays on the step's path (JIT): a
// module is loaded where its kernels launch.
var (
	jitAheadMu   sync.Mutex
	jitAheadBusy = map[string]chan struct{}{} // closed once the image is at hand, or failed
	jitAheadImgs = map[string][]byte{}        // compiled, not loaded yet
	jitAheadSem  = make(chan struct{}, min(2, max(1, runtime.NumCPU()/2)))
)

// jitCompileAhead compiles s on a worker. The channel is closed once its
// image is at hand (JIT loads it), at once when it is loaded or on disk.
// A source that does not compile closes it too: JIT then gives the error.
func jitCompileAhead(s JITSource) <-chan struct{} {
	api := jitSyms()
	key, src, opts := jitKeyed(api, s)
	jitAheadMu.Lock()
	if ch, ok := jitAheadBusy[key]; ok {
		jitAheadMu.Unlock()
		return ch
	}
	ch := make(chan struct{})
	jitAheadBusy[key] = ch
	jitAheadMu.Unlock()
	jitMu.Lock()
	_, loaded := jitLoaded[key]
	jitMu.Unlock()
	path := ""
	if dir := jitCacheDir(); dir != "" {
		path = filepath.Join(dir, key+".cubin")
	}
	if fi, err := os.Stat(path); loaded || path != "" && err == nil && fi.Size() > 0 {
		close(ch)
		return ch
	}
	go func() {
		defer close(ch)
		jitAheadSem <- struct{}{}
		defer func() { <-jitAheadSem }()
		image, err := jitCompile(api, s.Name, src, opts)
		if err != nil {
			return
		}
		jitAheadMu.Lock()
		jitAheadImgs[key] = image
		jitAheadMu.Unlock()
		jitSaveImage(path, image)
	}()
	return ch
}

// jitSaveImage writes image at path, beside and renamed: another process
// reads a whole image or none.
func jitSaveImage(path string, image []byte) {
	if path == "" || os.MkdirAll(filepath.Dir(path), 0o755) != nil {
		return
	}
	tmp := fmt.Sprintf("%s.%d.tmp", path, os.Getpid())
	if os.WriteFile(tmp, image, 0o644) == nil {
		_ = os.Rename(tmp, path)
	}
}

// jitDevice is the first GPU's backend, while one is open: JIT modules
// load into its context (jitBuild).
var jitDevice atomic.Pointer[C.struct_ggml_backend]

func jitBuild(api *jitAPI, key, name, src string, opts []string) (*JITKernel, error) {
	jitAheadMu.Lock()
	image := jitAheadImgs[key]
	delete(jitAheadImgs, key)
	jitAheadMu.Unlock()
	path := ""
	if dir := jitCacheDir(); dir != "" {
		path = filepath.Join(dir, key+".cubin")
		if len(image) == 0 {
			image, _ = os.ReadFile(path)
		}
	}
	if len(image) == 0 {
		var err error
		if image, err = jitCompile(api, name, src, opts); err != nil {
			return nil, err
		}
		jitSaveImage(path, image)
	}
	cname := C.CString(name)
	defer C.free(unsafe.Pointer(cname))
	// A module loads into the context of the thread's current device, and
	// the kernels run on the first GPU: a thread that ran another device's
	// work (#448) has that one current. A synchronize of the first makes
	// it current on this thread.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if be := jitDevice.Load(); be != nil {
		C.ggml_backend_synchronize(C.ggml_backend_t(be))
	}
	id := C.memdoorllm_jit_call_load(api.load, unsafe.Pointer(&image[0]), C.size_t(len(image)), cname)
	if id < 0 {
		return nil, fmt.Errorf("ggml: JIT kernel %s did not load (CUDA error %d)", name, -id)
	}
	return &JITKernel{id: int32(id), Name: name}, nil
}

func jitCompile(api *jitAPI, name, src string, opts []string) ([]byte, error) {
	csrc, cname := C.CString(src), C.CString(name+".cu")
	defer C.free(unsafe.Pointer(csrc))
	defer C.free(unsafe.Pointer(cname))
	copts := make([]*C.char, len(opts))
	for i, o := range opts {
		copts[i] = C.CString(o)
		defer C.free(unsafe.Pointer(copts[i]))
	}
	var optp **C.char
	if len(copts) > 0 {
		// Go memory holding C pointers only: cgo allows it.
		optp = &copts[0]
	}
	const logCap = 16 << 10
	log := (*C.char)(C.malloc(logCap))
	defer C.free(unsafe.Pointer(log))
	var image unsafe.Pointer
	var size C.size_t
	rc := C.memdoorllm_jit_call_compile(api.compile, csrc, cname, optp, C.int(len(copts)), &image, &size, log, logCap)
	if rc != 0 {
		return nil, fmt.Errorf("ggml: JIT kernel %s did not compile (%d): %s", name, int(rc), C.GoString(log))
	}
	defer C.memdoorllm_jit_call_free(api.free, image)
	return C.GoBytes(image, C.int(size)), nil
}

// JITLaunch is a JIT node's launch: its grid and block, its dynamic shared
// bytes, six int32 parameters (floats by JITFloat), and NoPDL for a kernel
// that cannot wait for the one before it (none of ours).
type JITLaunch struct {
	Grid   [3]int
	Block  [2]int
	Shared int
	Params [6]int32
	NoPDL  bool
}

// JITFloat is f's bits, for a JITLaunch parameter.
func JITFloat(f float32) int32 { return *(*int32)(unsafe.Pointer(&f)) }

// jitNode is the node that runs k with launch l: of type typ and shape ne
// (at most 4 dims, ne[0] first), with srcs as its sources 0..9 in order
// (nil for none). shape0 is a source of the node's shape that ggml_top_k
// is made from: ggml_top_k(ctx, a, k) takes the node's shape from a, so a
// gets the out shape by a reshape of srcs[0] when it holds as many
// elements, else the caller gives a tensor of that shape.
func jitNode(ctx *C.struct_ggml_context, k *JITKernel, l JITLaunch, typ C.enum_ggml_type, ne [4]int64, srcs []*C.struct_ggml_tensor) *C.struct_ggml_tensor {
	if len(srcs) == 0 || len(srcs) > 10 {
		panic("ggml: a JIT node takes 1 to 10 sources")
	}
	// ggml_top_k makes [k, ne1, ne2, ne3] of I32 from a [>=k, ne1, ne2, ne3]
	// of F32 (ggml-cuda's supports_op): a 4-d F32 tensor of the out shape,
	// no data read, as a.
	a := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F32, C.int64_t(ne[0]), C.int64_t(ne[1]), C.int64_t(ne[2]), C.int64_t(ne[3]))
	nd := C.ggml_top_k(ctx, a, C.int(ne[0]))
	nd._type = typ
	nd.nb[0] = C.ggml_type_size(typ)
	nd.nb[1] = nd.nb[0] * C.size_t(ne[0]) / C.size_t(C.ggml_blck_size(typ))
	nd.nb[2] = nd.nb[1] * C.size_t(ne[1])
	nd.nb[3] = nd.nb[2] * C.size_t(ne[2])
	nd.op_params[1] = 13
	nd.op_params[2] = C.int32_t(k.id)
	for i := 0; i < 3; i++ {
		nd.op_params[3+i] = C.int32_t(max(1, l.Grid[i]))
	}
	nd.op_params[6] = C.int32_t(max(1, l.Block[0]))
	nd.op_params[7] = C.int32_t(max(1, l.Block[1]))
	nd.op_params[8] = C.int32_t(l.Shared)
	if l.NoPDL {
		nd.op_params[9] = 1
	}
	for i, p := range l.Params {
		nd.op_params[10+i] = C.int32_t(p)
	}
	for i := 0; i < 10; i++ {
		nd.src[i] = nil
	}
	for i, s := range srcs {
		nd.src[i] = s
	}
	return nd
}

// JITRun is a node running k over inputs (their tensors as they are, no
// cast or copy: the kernel reads their ne and nb), its result of type dt and
// shape. For tests and for a model's own kernels.
func (b *Backend) JITRun(k *JITKernel, l JITLaunch, dt engine.DType, shape []int, inputs ...engine.Tensor) engine.Tensor {
	ts := make([]*tensor, len(inputs))
	for i, in := range inputs {
		ts[i] = as(in)
	}
	typ := C.enum_ggml_type(C.GGML_TYPE_F32)
	switch dt {
	case engine.I32:
		typ = C.GGML_TYPE_I32
	case engine.F32:
	case engine.F16:
		typ = C.GGML_TYPE_F16
	case engine.BF16:
		typ = C.GGML_TYPE_BF16
	default:
		panic(fmt.Sprintf("ggml: a JIT node of dtype %v", dt))
	}
	return b.op(dt, shape, ts, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		srcs := make([]*C.struct_ggml_tensor, len(ts))
		for i, t := range ts {
			srcs[i] = t.t
		}
		m := ne(shape)
		return jitNode(ctx, k, l, typ, [4]int64{int64(m[0]), int64(m[1]), int64(m[2]), int64(m[3])}, srcs)
	})
}

// jitClockBody writes the device's clock (ns) when it runs: launched
// without PDL, after every kernel before it has ended.
const jitClockBody = `
extern "C" __global__ void mdj_clock(const mdj_args a) {
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	*(unsigned long long *) a.dst = t;
}
`

// JITClock is a node that reads the device's clock when the graph reaches
// it: nodes run in the order they were made, so two clocks around some
// work time it on the device, without the host's cost of building and
// launching the graph. dep is any tensor (a node needs a source). nil
// without the JIT.
func (b *Backend) JITClock(dep engine.Tensor) engine.Tensor {
	k, err := b.JIT(JITSource{Name: "mdj_clock", Body: jitClockBody})
	if err != nil {
		return nil
	}
	return b.JITRun(k, JITLaunch{Grid: [3]int{1, 1, 1}, Block: [2]int{1, 1}, NoPDL: true}, engine.I32, []int{2}, dep)
}

// ClockNS is the time a JITClock read, in ns.
func (b *Backend) ClockNS(t engine.Tensor) uint64 {
	v := b.Ints(t)
	return uint64(uint32(v[0])) | uint64(uint32(v[1]))<<32
}

// jitEvictBody adds 1 to every value of source 0 (n float4s, param 0): run
// over a buffer larger than the L2, it leaves none of what ran before in it.
const jitEvictBody = `
extern "C" __global__ void mdj_evict(const mdj_args a) {
	float4 * p = (float4 *) a.src[0];
	for (mdj_i64 i = (mdj_i64) blockIdx.x * blockDim.x + threadIdx.x; i < a.p[0]; i += (mdj_i64) gridDim.x * blockDim.x) {
		float4 v = p[i];
		v.x += 1.0f;
		p[i] = v;
	}
}
`

// JITEvict is a node that reads and writes all of buf (F32, in place): the
// work after it finds the L2 cold, as a step's layer finds its weights.
func (b *Backend) JITEvict(buf engine.Tensor) engine.Tensor {
	k, err := b.JIT(JITSource{Name: "mdj_evict", Body: jitEvictBody})
	if err != nil {
		return nil
	}
	n := numel(as(buf).shape) / 4
	return b.JITRun(k, JITLaunch{Grid: [3]int{1024, 1, 1}, Block: [2]int{256, 1}, NoPDL: true, Params: [6]int32{int32(n)}}, engine.I32, []int{2}, buf)
}
