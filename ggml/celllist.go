//go:build ggml

package ggml

import "sync"

// cellListBody lists, for each row (a block each), the cells its attention
// reads: the R cells of each of its best n_top groups in the order of its
// tokens, then its own unfinished group's, then padding (-1). Any selection
// of the best n_top will do for src[0]: only the lowest score in it is read,
// and which of the groups tied there are in is told by the tokens' order, not
// by where the groups lie or by the order they were selected in. MODE 1 is
// the list's mask (F16), -Inf at -1. p: n_res, nb, n_top.
//
// src: 0 the selection [n_top, B], 1 the scores [nb, B] by place in the
// store, 2 the unfinished groups' cells [R, B], -1 for none, 3 the row's
// groups in the order of its tokens [nb, B], -1 past them.
const cellListBody = `
extern "C" __global__ void mdj_cell_list(const mdj_args a) {
	const int row = blockIdx.x, n_res = a.p[0];
#if MODE == 1
	const int * list = (const int *) a.src[0] + row * (a.nb[0][1] / 4);
	unsigned short * dm = (unsigned short *) a.dst + row * (a.nb[MDJ_DST][3] / 2);
	MDJ_WAIT();
	for (int e = threadIdx.x; e < n_res; e += blockDim.x) dm[e] = list[e] < 0 ? 0xFC00 : 0;
#else
	const int nb = a.p[1], n_top = a.p[2];
	const int * top = (const int *) a.src[0] + row * (a.nb[0][1] / 4);
	const float * sc = (const float *) a.src[1] + row * (a.nb[1][1] / 4);
	const int * own = (const int *) a.src[2] + row * (a.nb[2][1] / 4);
	const int * order = (const int *) a.src[3] + row * (a.nb[3][1] / 4);
	int * dl = (int *) a.dst + row * (a.nb[MDJ_DST][1] / 4);
	__shared__ float low[256];
	__shared__ int count[256];
	MDJ_WAIT();
	float v = __int_as_float(0x7f800000);
	for (int k = threadIdx.x; k < n_top; k += blockDim.x) v = fminf(v, sc[top[k]]);
	low[threadIdx.x] = v;
	__syncthreads();
	for (int s = blockDim.x / 2; s > 0; s /= 2) {
		if (threadIdx.x < s) low[threadIdx.x] = fminf(low[threadIdx.x], low[threadIdx.x + s]);
		__syncthreads();
	}
	v = low[0];
	__syncthreads();
	if (threadIdx.x == 0) count[0] = 0;
	__syncthreads();
	int above = 0; // the selected above the lowest
	for (int k = threadIdx.x; k < n_top; k += blockDim.x) above += sc[top[k]] > v;
	atomicAdd(&count[0], above);
	__syncthreads();
	const int n_tied = n_top - count[0]; // the places left to those at it
	__syncthreads();
	int listed = 0, seen = 0;
	// 32 groups a thread at a time, a bit each.
	for (int p0 = 0; p0 < nb && order[p0] >= 0; p0 += 32 * blockDim.x) {
		const int at = p0 + 32 * threadIdx.x;
		unsigned in = 0, tied = 0;
		for (int i = 0; i < 32 && at + i < nb; ++i) {
			const int g = order[at + i];
			if (g < 0) break;
			const float s = sc[g];
			in |= (unsigned) (s > v) << i;
			tied |= (unsigned) (s == v) << i;
		}
		count[threadIdx.x] = __popc(tied);
		__syncthreads();
		int before = 0, all = 0;
		for (int t = 0; t < (int) blockDim.x; ++t) { before += t < (int) threadIdx.x ? count[t] : 0; all += count[t]; }
		__syncthreads();
		const int left = n_tied - seen - before;
		while (tied != 0 && __popc(tied) > left) tied &= ~(0x80000000u >> __clz(tied));
		in |= tied;
		seen += all;
		count[threadIdx.x] = __popc(in);
		__syncthreads();
		before = 0, all = 0;
		for (int t = 0; t < (int) blockDim.x; ++t) { before += t < (int) threadIdx.x ? count[t] : 0; all += count[t]; }
		__syncthreads();
		for (int e = (listed + before) * R; in != 0; in &= in - 1, e += R) {
			const int g = order[at + __ffs(in) - 1];
			for (int i = 0; i < R; ++i) dl[e + i] = g * R + i;
		}
		listed += all;
	}
	const int e0 = listed * R;
	if (threadIdx.x < R) dl[e0 + threadIdx.x] = own[threadIdx.x];
	for (int e = e0 + R + threadIdx.x; e < n_res; e += blockDim.x) dl[e] = -1;
#endif
	MDJ_LAUNCH_NEXT();
}
`

var cellListKernels sync.Map // [2]int{r, mode} -> *JITKernel

// cellListKernel is cellListBody compiled, nil where the backend compiles
// no kernels.
func (b *Backend) cellListKernel(r, mode int) *JITKernel {
	if !b.JITAvailable() {
		return nil
	}
	key := [2]int{r, mode}
	if k, ok := cellListKernels.Load(key); ok {
		return k.(*JITKernel)
	}
	k, err := b.JIT(JITSource{Name: "mdj_cell_list", Body: cellListBody, Defines: map[string]int{"R": r, "MODE": mode}})
	if err != nil {
		return nil
	}
	cellListKernels.Store(key, k)
	return k
}
