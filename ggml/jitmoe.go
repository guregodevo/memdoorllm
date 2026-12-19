//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"fmt"
	"strconv"
	"sync/atomic"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// The experts of an MoE layer on JIT kernels (jit.go): any model's experts
// reach them through GatherQuantMatmul, whatever its family.
//
// What is compiled and what is not, as a JVM's JIT splits them: the model's
// shapes (a row's width IN) and the variant (PT tokens staged a pass, WARPS
// a block, UNROLL blocks of weights loaded ahead, GATED) are constants of
// the image; the step's tokens, the experts they chose and how many chose
// each are read when it runs, from the route table. One image serves every
// step; which variant runs at a token count is chosen when the graph is
// built (jitMoEPick), from measurement.

// jitMoEOn: an MoE layer's expert matmuls over at most jitMoEMaxTok tokens
// run the JIT kernels in place of ggml_mul_mat_id where the site's plan,
// measured on the card the first time a forward meets it, says they are
// faster; a prompt's chunk keeps ggml's tiles. On unless
// MEMDOORLLM_GGML_JIT_MOE=0 (finding 389).
func jitMoEOn() bool { return envvar.Getenv("MEMDOORLLM_GGML_JIT_MOE") != "0" }

// jitMoEMaxTok is the most tokens a step the kernels take: the route
// table's lists are this long.
const jitMoEMaxTok = 64

// jitRouteBody makes the route table from ids ne (K, T): for each expert e,
// its count then its slots i = t*K + k in i's order, the node ne (1+MAXP,
// E) i32. One block: the ids into shared memory with one load a thread,
// then a thread an expert scans them in order. A layer's gate, up and down
// read the table: the ids are scanned once a layer, and an expert no token
// chose costs its blocks one load.
const jitRouteBody = `
extern "C" __global__ void __launch_bounds__(1024) mdj_moe_route(const mdj_args a) {
	__shared__ int ids[64 * 32];
	__shared__ int slot;
	const int K = (int) a.ne[0][0], T = (int) a.ne[0][1], E = (int) a.ne[MDJ_DST][1];
	MDJ_WAIT();
	MDJ_LAUNCH_NEXT();
	for (int i = threadIdx.x; i < K * T; i += blockDim.x) {
		ids[i] = *(const int *) (a.src[0] + (i % K) * a.nb[0][0] + (i / K) * a.nb[0][1]);
	}
	// Profiling (source 1, the tier that collects): one route call in PROF_EVERY
	// (the layers in turn) into the next free sample, [T, K, E, ids...], while there is one.
	int * prof = (int *) a.src[1];
	if (prof != 0 && threadIdx.x == 0) slot = atomicAdd(prof, 1);
	__syncthreads();
	if (prof != 0 && slot % PROF_EVERY == 0 && slot / PROF_EVERY < PROF_CAP) {
		int * smp = prof + 1 + slot / PROF_EVERY * PROF_STRIDE;
		for (int i = threadIdx.x; i < K * T; i += blockDim.x) smp[3 + i] = ids[i];
		if (threadIdx.x == 0) { smp[0] = T; smp[1] = K; smp[2] = E; }
	}
	for (int e = threadIdx.x; e < E; e += blockDim.x) {
		int * out = (int *) (a.dst + (mdj_i64) e * a.nb[MDJ_DST][1]);
		int n = 0;
		for (int i = 0; i < K * T; i++) {
			if (ids[i] == e) out[1 + n++] = i;
		}
		out[0] = n;
	}
}
`

// jitMoEBody: out[o, k, t] = W_e[o, :] · x[:, a, t] for each slot (t, k)
// of expert e in the route table, W_e the expert's Q4_1 rows (ggml's
// block_q4_1: f16 d, f16 m, 16 bytes of nibbles; a value is d*q + m), on
// the tensor cores.
//
// A block is one expert's WARPS*16 output rows (grid x: OUT/(WARPS*16),
// grid y: the experts); an expert with no slot leaves. It stages PT slots'
// inputs at a time in shared memory as f16, with each 32-value block's sum
// in f32. Each warp reads its 16 rows' weights a block of 32 values at a
// time: the nibbles go to f16 exactly (0x6400|q is 1024+q), two m16n8k16
// MMAs give the rows' sums of q*x for the MMA's 8 columns (column n reads
// staged slot n % PT: the columns past PT repeat and are dropped), and each
// row adds d*that + m*sum(x) in f32. Past PT slots the expert's weights are
// read again, from L2. A small PT keeps shared memory small and the blocks
// on an SM many; a large one reads the weights once for many slots: which
// wins depends on the tokens a step, and is measured.
//
// Sources: 0 the weights ne (IN, OUT, E), 1 the input f32 ne (IN, A, T), 2
// the route table; the node ne (OUT, K, T) f32. With GATED, source 3 is a
// second weight of the same shape (up) and the result silu(W·x) * (U·x).
const jitMoEBody = `
#define NB (IN / 32)
#define SX (IN + 8)
typedef unsigned int u32;
static __device__ __forceinline__ float mdj_h2f(unsigned short h) {
	float f;
	asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
	return f;
}
static __device__ __forceinline__ unsigned short mdj_f2h(float f) {
	unsigned short h;
	asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
	return h;
}
// Two nibbles at bits [0,4) and [16,20) as f16x2 (q0, q1), exactly.
static __device__ __forceinline__ u32 mdj_q2h(u32 v) {
	u32 r = (v & 0x000F000Fu) | 0x64006400u;
	asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(r) : "r"(0x64006400u));
	return r;
}
static __device__ __forceinline__ void mdj_mma(float * c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
		: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// A row's block, as this lane needs it: d and m, and the bytes 2t, 2t+1
// (low half) and 2t+8, 2t+9 (high half) of its nibbles.
struct mdj_wb { u32 dm, q; };
static __device__ __forceinline__ mdj_wb mdj_load(const char * blk, int t) {
	mdj_wb w;
	w.dm = *(const u32 *) blk;
	const unsigned short * q = (const unsigned short *) (blk + 4);
	w.q = (u32) q[t] | ((u32) q[t + 4] << 16);
	return w;
}
#if CPASYNC
static __device__ __forceinline__ u32 mdj_smem(const void * p) {
	u32 r;
	asm("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(r) : "l"(p));
	return r;
}
static __device__ __forceinline__ void mdj_cp16(u32 dst, const void * src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
static __device__ __forceinline__ void mdj_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> static __device__ __forceinline__ void mdj_cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// A stage: a warp's 16 rows of UNROLL blocks, a row's bytes contiguous.
#define ROWB (UNROLL * 20)
#define STAGEB (16 * ROWB)
#endif

// The A fragment's two values for one row: k-step 0 the low nibbles of
// bytes (b, b+1), k-step 1 the high ones; v holds bytes b, b+1 at [0,16).
static __device__ __forceinline__ u32 mdj_lo(u32 v) { return mdj_q2h((v & 0xFu) | ((v & 0xF00u) << 8)); }
static __device__ __forceinline__ u32 mdj_hi(u32 v) { return mdj_q2h(((v >> 4) & 0xFu) | ((v & 0xF000u) << 4)); }

// The 16 rows' sums for one block of 32 values, scaled into acc.
static __device__ __forceinline__ void mdj_block(float * acc, const mdj_wb & w0, const mdj_wb & w1, const unsigned short * xs,
		const float * sxs, int blk, int g, int t) {
	const u32 * xr = (const u32 *) (xs + (g % PT) * SX + blk * 32);
	const u32 b00 = xr[t], b01 = xr[t + 4], b10 = xr[t + 8], b11 = xr[t + 12];
	float c[4] = {0.f, 0.f, 0.f, 0.f};
	mdj_mma(c, mdj_lo(w0.q), mdj_lo(w1.q), mdj_lo(w0.q >> 16), mdj_lo(w1.q >> 16), b00, b01);
	mdj_mma(c, mdj_hi(w0.q), mdj_hi(w1.q), mdj_hi(w0.q >> 16), mdj_hi(w1.q >> 16), b10, b11);
	const float d0 = mdj_h2f(w0.dm & 0xffff), m0 = mdj_h2f(w0.dm >> 16);
	const float d1 = mdj_h2f(w1.dm & 0xffff), m1 = mdj_h2f(w1.dm >> 16);
	const float s0 = sxs[((2 * t) % PT) * NB + blk], s1 = sxs[((2 * t + 1) % PT) * NB + blk];
	acc[0] += d0 * c[0] + m0 * s0;
	acc[1] += d0 * c[1] + m0 * s1;
	acc[2] += d1 * c[2] + m1 * s0;
	acc[3] += d1 * c[3] + m1 * s1;
}

extern "C" __global__ void __launch_bounds__(WARPS * 32) mdj_moe_q41(const mdj_args a) {
	__shared__ __align__(16) unsigned short xs[PT * SX];
	__shared__ float sxs[PT * NB];
#if KSPLIT > 1
	__shared__ float red[WARPS][32][GATED ? 8 : 4];
#endif
#if CPASYNC
	__shared__ __align__(16) char ring[WARPS][STAGES][(GATED ? 2 : 1) * STAGEB];
#endif
	const int e = blockIdx.y;
	const int K = (int) a.ne[MDJ_DST][1];
	const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
	const int g = lane / 4, t = lane % 4;
	MDJ_WAIT();
#if !LATE_NEXT
	MDJ_LAUNCH_NEXT();
#endif
#if DENSE
	// A dense weight: one expert every token chose, slot i token i (x ne
	// (in, 1, M), dst ne (out, 1, M)), the route the identity.
	const int np = (int) a.ne[1][2];
#define MDJ_SLOT(j) (j)
#else
	const int * route = (const int *) (a.src[2] + (mdj_i64) e * a.nb[2][1]);
	const int np = route[0];
#define MDJ_SLOT(j) route[1 + (j)]
#endif
	// The expert's slots in chunks of PT, chunk z, z + gridDim.z, ... in
	// block z: with gridDim.z chunks spread (the variant's spread), a hot
	// expert's chunks run side by side, not one after another.
	if (np <= (int) blockIdx.z * PT) return;
	// KSPLIT warps share 16 rows, each a KSPLIT-th of the input's blocks.
	const int rw = warp / KSPLIT, ks = warp % KSPLIT;
	const int r0 = blockIdx.x * (WARPS / KSPLIT * 16) + rw * 16 + g, r1 = r0 + 8;
	const int kb0 = ks * (NB / KSPLIT), kb1 = kb0 + NB / KSPLIT;
	const char * w0p = a.src[0] + (mdj_i64) e * a.nb[0][2] + (mdj_i64) r0 * a.nb[0][1];
	const char * w1p = a.src[0] + (mdj_i64) e * a.nb[0][2] + (mdj_i64) r1 * a.nb[0][1];
#if GATED
	const char * u0p = a.src[3] + (mdj_i64) e * a.nb[3][2] + (mdj_i64) r0 * a.nb[3][1];
	const char * u1p = a.src[3] + (mdj_i64) e * a.nb[3][2] + (mdj_i64) r1 * a.nb[3][1];
#endif
	for (int p0 = blockIdx.z * PT; p0 < np; p0 += gridDim.z * PT) {
		const int npc = min(PT, np - p0);
		if (p0 > (int) blockIdx.z * PT) __syncthreads();
		// Stage slots p0..p0+npc-1: float4s, a thread's 4 loads issued
		// before any is used, a block's sum over the 8 lanes that read it.
		const int nf = npc * (IN / 4);
		for (int f0 = 0; f0 < nf; f0 += 4 * WARPS * 32) {
			float4 v[4];
#pragma unroll
			for (int j = 0; j < 4; j++) {
				const int f = f0 + j * WARPS * 32 + threadIdx.x;
				v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
				if (f < nf) {
					const int n = f / (IN / 4), c = f % (IN / 4);
					const int i = MDJ_SLOT(p0 + n);
					const char * xr = a.src[1] + (mdj_i64) (i / K) * a.nb[1][2] + (A_ONE ? 0 : (mdj_i64) (i % K) * a.nb[1][1]);
					v[j] = ((const float4 *) xr)[c];
				}
			}
#pragma unroll
			for (int j = 0; j < 4; j++) {
				const int f = f0 + j * WARPS * 32 + threadIdx.x;
				float sum = v[j].x + v[j].y + v[j].z + v[j].w;
				sum += __shfl_xor_sync(0xffffffff, sum, 4);
				sum += __shfl_xor_sync(0xffffffff, sum, 2);
				sum += __shfl_xor_sync(0xffffffff, sum, 1);
				if (f < nf) {
					const int n = f / (IN / 4), c = f % (IN / 4);
					uint2 h;
					h.x = (u32) mdj_f2h(v[j].x) | ((u32) mdj_f2h(v[j].y) << 16);
					h.y = (u32) mdj_f2h(v[j].z) | ((u32) mdj_f2h(v[j].w) << 16);
					*(uint2 *) (xs + n * SX + c * 4) = h;
					if ((c & 7) == 0) sxs[n * NB + c / 8] = sum;
				}
			}
		}
		__syncthreads();
		float acc[4] = {0.f, 0.f, 0.f, 0.f};
#if GATED
		float accu[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#if CPASYNC
		// Weights through a ring of STAGES in shared memory: each group's
		// rows copied 16 bytes at a time (cp.async: no register held while
		// in flight), STAGES-1 groups ahead of the one read.
		{
			const char * wbase = a.src[0] + (mdj_i64) e * a.nb[0][2] + (mdj_i64) (r0 - g) * a.nb[0][1];
#if GATED
			const char * ubase = a.src[3] + (mdj_i64) e * a.nb[3][2] + (mdj_i64) (r0 - g) * a.nb[3][1];
#endif
			const int ng = (kb1 - kb0) / UNROLL;
			char * my = ring[warp][0];
			auto issue = [&](int grp) {
				if (grp < ng) {
					char * st = my + (grp % STAGES) * (GATED ? 2 : 1) * STAGEB;
					const int b0 = kb0 + grp * UNROLL;
					for (int c = lane; c < 16 * (ROWB / 16); c += 32) {
						const int r = c / (ROWB / 16), part = c % (ROWB / 16);
						mdj_cp16(mdj_smem(st + r * ROWB + part * 16), wbase + (mdj_i64) r * a.nb[0][1] + b0 * 20 + part * 16);
#if GATED
						mdj_cp16(mdj_smem(st + STAGEB + r * ROWB + part * 16), ubase + (mdj_i64) r * a.nb[3][1] + b0 * 20 + part * 16);
#endif
					}
				}
				mdj_cp_commit();
			};
#pragma unroll
			for (int s = 0; s < STAGES - 1; s++) issue(s);
			for (int grp = 0; grp < ng; grp++) {
				mdj_cp_wait<STAGES - 2>();
				__syncwarp();
				const char * st = my + (grp % STAGES) * (GATED ? 2 : 1) * STAGEB;
				mdj_wb c0[UNROLL], c1[UNROLL];
#if GATED
				mdj_wb d0[UNROLL], d1[UNROLL];
#endif
#pragma unroll
				for (int j = 0; j < UNROLL; j++) {
					c0[j] = mdj_load(st + g * ROWB + j * 20, t);
					c1[j] = mdj_load(st + (g + 8) * ROWB + j * 20, t);
#if GATED
					d0[j] = mdj_load(st + STAGEB + g * ROWB + j * 20, t);
					d1[j] = mdj_load(st + STAGEB + (g + 8) * ROWB + j * 20, t);
#endif
				}
				__syncwarp();
				issue(grp + STAGES - 1);
				const int b0 = kb0 + grp * UNROLL;
#pragma unroll
				for (int j = 0; j < UNROLL; j++) {
					mdj_block(acc, c0[j], c1[j], xs, sxs, b0 + j, g, t);
#if GATED
					mdj_block(accu, d0[j], d1[j], xs, sxs, b0 + j, g, t);
#endif
				}
			}
			mdj_cp_wait<0>();
		}
#elif PIPE
		// Double-buffered: the next UNROLL blocks' loads are in flight
		// while this group's MMAs run.
		mdj_wb w0[UNROLL], w1[UNROLL];
#if GATED
		mdj_wb u0[UNROLL], u1[UNROLL];
#endif
#pragma unroll
		for (int j = 0; j < UNROLL; j++) {
			w0[j] = mdj_load(w0p + (kb0 + j) * 20, t);
			w1[j] = mdj_load(w1p + (kb0 + j) * 20, t);
#if GATED
			u0[j] = mdj_load(u0p + (kb0 + j) * 20, t);
			u1[j] = mdj_load(u1p + (kb0 + j) * 20, t);
#endif
		}
		for (int b0 = kb0; b0 < kb1; b0 += UNROLL) {
			mdj_wb c0[UNROLL], c1[UNROLL];
#if GATED
			mdj_wb d0[UNROLL], d1[UNROLL];
#endif
#pragma unroll
			for (int j = 0; j < UNROLL; j++) {
				c0[j] = w0[j];
				c1[j] = w1[j];
#if GATED
				d0[j] = u0[j];
				d1[j] = u1[j];
#endif
			}
			if (b0 + UNROLL < kb1) {
#pragma unroll
				for (int j = 0; j < UNROLL; j++) {
					w0[j] = mdj_load(w0p + (b0 + UNROLL + j) * 20, t);
					w1[j] = mdj_load(w1p + (b0 + UNROLL + j) * 20, t);
#if GATED
					u0[j] = mdj_load(u0p + (b0 + UNROLL + j) * 20, t);
					u1[j] = mdj_load(u1p + (b0 + UNROLL + j) * 20, t);
#endif
				}
			}
#pragma unroll
			for (int j = 0; j < UNROLL; j++) {
				mdj_block(acc, c0[j], c1[j], xs, sxs, b0 + j, g, t);
#if GATED
				mdj_block(accu, d0[j], d1[j], xs, sxs, b0 + j, g, t);
#endif
			}
		}
#else
		for (int b0 = kb0; b0 < kb1; b0 += UNROLL) {
			mdj_wb w0[UNROLL], w1[UNROLL];
#if GATED
			mdj_wb u0[UNROLL], u1[UNROLL];
#endif
#pragma unroll
			for (int j = 0; j < UNROLL; j++) {
				w0[j] = mdj_load(w0p + (b0 + j) * 20, t);
				w1[j] = mdj_load(w1p + (b0 + j) * 20, t);
#if GATED
				u0[j] = mdj_load(u0p + (b0 + j) * 20, t);
				u1[j] = mdj_load(u1p + (b0 + j) * 20, t);
#endif
			}
#pragma unroll
			for (int j = 0; j < UNROLL; j++) {
				mdj_block(acc, w0[j], w1[j], xs, sxs, b0 + j, g, t);
#if GATED
				mdj_block(accu, u0[j], u1[j], xs, sxs, b0 + j, g, t);
#endif
			}
		}
#endif
#if KSPLIT > 1
		// The KSPLIT warps' sums added in their order by the first.
#pragma unroll
		for (int c = 0; c < 4; c++) {
			red[warp][lane][c] = acc[c];
#if GATED
			red[warp][lane][4 + c] = accu[c];
#endif
		}
		__syncthreads();
		if (ks == 0) {
#pragma unroll
			for (int c = 0; c < 4; c++) {
#pragma unroll
				for (int o = 1; o < KSPLIT; o++) {
					acc[c] += red[warp + o][lane][c];
#if GATED
					accu[c] += red[warp + o][lane][4 + c];
#endif
				}
			}
		}
		__syncthreads();
		if (ks != 0) continue;
#endif
#pragma unroll
		for (int c = 0; c < 4; c++) {
			const int n = 2 * t + (c & 1);
			if (n >= npc) continue;
			float v = acc[c];
#if GATED
			v = v / (1.f + __expf(-v)) * accu[c];
#endif
			const int i = MDJ_SLOT(p0 + n);
			const int r = c < 2 ? r0 : r1;
			*(float *) (a.dst + (mdj_i64) r * 4 + (mdj_i64) (i % K) * a.nb[MDJ_DST][1] + (mdj_i64) (i / K) * a.nb[MDJ_DST][2]) = v;
		}
	}
#if LATE_NEXT
	// The next kernel's blocks land once this block's work is done: landed
	// early, they wait on the SMs holding the shared memory and registers
	// this kernel's later blocks need.
	MDJ_LAUNCH_NEXT();
#endif
}
`

// jitMoEVariant is a variant of the expert kernel: its compile-time knobs.
// jitLateNext signals PDL's next kernel at the end of each block, not at
// its start (MEMDOORLLM_GGML_JIT_MOE_LATE=1): a step's measure, the tuner's
// clocks launch without PDL and cannot see it.
var jitLateNext = func() int {
	if envvar.Getenv("MEMDOORLLM_GGML_JIT_MOE_LATE") == "1" {
		return 1
	}
	return 0
}()

type jitMoEVariant struct {
	PT, Warps, Unroll, Pipe, KSplit, Async, Stages int
	// Spread: an expert's chunks of PT slots over the grid's z (as many
	// blocks as T tokens can make chunks), not walked by one block.
	Spread int
}

// zs is the grid's z for T tokens: the most chunks an expert can have.
func (v jitMoEVariant) zs(T int) int {
	if v.Spread == 0 {
		return 1
	}
	return (T + v.PT - 1) / v.PT
}

// rows is the output rows a block of the variant computes.
func (v jitMoEVariant) rows() int { return v.Warps / max(1, v.KSplit) * 16 }

// fits reports whether the variant takes weights of in values a row and
// out rows: whole groups of UNROLL blocks in each warp's share of the
// input, whole blocks of rows, the staged inputs in static shared memory.
func (v jitMoEVariant) fits(in, out int) bool {
	ks := max(1, v.KSplit)
	nb := in / 32
	ring := 0
	if v.Async == 1 {
		ring = v.Warps * v.Stages * 16 * v.Unroll * 20 * 2
		if (v.Unroll*20)%16 != 0 || (in/32*20)%16 != 0 || v.Stages < 2 {
			return false
		}
	}
	return in%32 == 0 && nb%ks == 0 && (nb/ks)%v.Unroll == 0 && v.Warps%ks == 0 && out%v.rows() == 0 &&
		v.PT*(in+8)*2+v.PT*(in/32)*4+v.Warps*32*8*4+ring <= 47<<10
}

// jitMoEPick is the variant for a step of T tokens over E experts, K a
// token, weights of in values a row and out rows: MEMDOORLLM_GGML_JIT_MOE_PT,
// _WARPS and _UNROLL when set, else from the slots an active expert
// expects. ok false for a shape the kernel does not take: in a multiple of
// 32 whose PT staged inputs fit static shared memory, out a multiple of the
// block's rows.
// jitMoESource is the expert kernel's source for variant v: in values a
// row, a token's input one (aOne) or one a slot, gated (two passes in one),
// dense (one weight, jitdense.go).
func jitMoESource(in int, aOne, gated, dense bool, v jitMoEVariant) JITSource {
	b := func(on bool) int {
		if on {
			return 1
		}
		return 0
	}
	return JITSource{Name: "mdj_moe_q41", Body: jitMoEBody, Defines: map[string]int{
		"IN": in, "PT": v.PT, "WARPS": v.Warps, "UNROLL": v.Unroll, "PIPE": v.Pipe, "KSPLIT": max(1, v.KSplit), "CPASYNC": v.Async, "STAGES": max(2, v.Stages), "LATE_NEXT": jitLateNext, "A_ONE": b(aOne), "GATED": b(gated), "DENSE": b(dense),
	}}
}

func jitMoEPick(T, E, K, in, out int, gated bool) (v jitMoEVariant, ok bool) {
	if in%32 != 0 || in == 0 {
		return v, false
	}
	// Slots an active expert expects: T*K over the experts at least one
	// token chose.
	active := float64(E) * (1 - pow1m(1/float64(E), T*K))
	per := float64(T*K) / max(active, 1)
	v = jitMoEVariant{PT: 8, Warps: 4, Unroll: 8, KSplit: 1, Spread: 1}
	switch {
	case per <= 2:
		v.PT = 2
	case per <= 4:
		v.PT = 4
	}
	if gated {
		v.Unroll = 4
	}
	env := func(name string, p *int, okv func(int) bool) {
		if x, err := strconv.Atoi(envvar.Getenv(name)); err == nil && okv(x) {
			*p = x
		}
	}
	env("MEMDOORLLM_GGML_JIT_MOE_PT", &v.PT, func(x int) bool { return x == 1 || x == 2 || x == 4 || x == 8 })
	env("MEMDOORLLM_GGML_JIT_MOE_WARPS", &v.Warps, func(x int) bool { return x == 2 || x == 4 || x == 8 })
	env("MEMDOORLLM_GGML_JIT_MOE_UNROLL", &v.Unroll, func(x int) bool { return x > 0 && x <= 16 })
	env("MEMDOORLLM_GGML_JIT_MOE_KSPLIT", &v.KSplit, func(x int) bool { return x == 1 || x == 2 || x == 4 || x == 8 })
	env("MEMDOORLLM_GGML_JIT_MOE_PIPE", &v.Pipe, func(x int) bool { return x == 0 || x == 1 })
	env("MEMDOORLLM_GGML_JIT_MOE_ASYNC", &v.Async, func(x int) bool { return x == 0 || x == 1 })
	env("MEMDOORLLM_GGML_JIT_MOE_SPREAD", &v.Spread, func(x int) bool { return x == 0 || x == 1 })
	env("MEMDOORLLM_GGML_JIT_MOE_STAGES", &v.Stages, func(x int) bool { return x >= 2 && x <= 8 })
	for v.Unroll > 1 && (in/32/max(1, v.KSplit))%v.Unroll != 0 {
		v.Unroll /= 2
	}
	// Fewer slots a block where a wide input does not fit its shared
	// memory (PT rows of IN+8 halves): at 6,656 and 19,968 (Muse Glimmer's)
	// eight did not, and no site ran its guess before its plan.
	for !v.fits(in, out) && v.PT > 1 && envvar.Getenv("MEMDOORLLM_GGML_JIT_MOE_PT") == "" {
		v.PT /= 2
	}
	return v, v.fits(in, out)
}

func pow1m(p float64, n int) float64 {
	r := 1.0
	for i := 0; i < n; i++ {
		r *= 1 - p
	}
	return r
}

// jitMoERoute is idx's route table for E experts (jitRouteBody), made once
// for each idx tensor: a layer's gathered matmuls share it. With prof, the
// route kernel also records the step's routing (jittune.go's profile).
func (b *Backend) jitMoERoute(ti *tensor, E, K, T int, prof *tensor) *tensor {
	if r := ti.jitRoute; r != nil && r.shape[0] == E {
		// Not one a Sweep freed: ids kept across steps (the tuner's, pinned
		// while a site is tuned a slice a tick) outlive a route made in one
		// step's graph, and a freed one's buffer faulted the next kernel
		// that read it (finding 395).
		memMu.Lock()
		freed := r.freed
		memMu.Unlock()
		if !freed {
			return r
		}
	}
	k, err := b.JIT(JITSource{Name: "mdj_moe_route", Body: jitRouteBody, Defines: map[string]int{"PROF_CAP": jitProfCap, "PROF_STRIDE": jitProfStride, "PROF_EVERY": jitProfEvery}})
	if err != nil {
		jitMoEWarn(err)
		return nil
	}
	ins := []*tensor{ti}
	if prof != nil {
		ins = append(ins, prof)
	}
	r := b.op(engine.I32, []int{E, 1 + jitMoEMaxTok}, ins, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		ids := C.ggml_reshape_2d(ctx, ti.t, C.int64_t(K), C.int64_t(T))
		srcs := []*C.struct_ggml_tensor{ids}
		if prof != nil {
			srcs = append(srcs, prof.t)
		}
		return jitNode(ctx, k, JITLaunch{Grid: [3]int{1, 1, 1}, Block: [2]int{min(1024, (E+31)/32*32), 1}}, C.GGML_TYPE_I32,
			[4]int64{1 + jitMoEMaxTok, int64(E), 1, 1}, srcs)
	})
	ti.jitRoute = r
	return r
}

// jitMoEGather is GatherQuantMatmul (up nil) or GatherQuantGated on the JIT
// kernels: q (and, gated, up) Q4_1 stacks ne (in, out, E), x [lead…, A, 1,
// in], idx [lead…, K]; keep are inputs held with it. Nil when off,
// unavailable or for a shape they do not take. A site with no plan is
// noted with sw, q's weight, and tuned before the next step (jitNoteSite).
func (b *Backend) jitMoEGather(tx, ti, q, up *tensor, sw jitSiteWeight, keep ...*tensor) engine.Tensor {
	if !jitMoEOn() || !b.JITAvailable() || jitSyms().arch < 80 || q.t._type != C.GGML_TYPE_Q4_1 || ti.dt != engine.I32 {
		return nil
	}
	xs, rs := tx.shape, ti.shape
	in, A, K := xs[len(xs)-1], xs[len(xs)-3], rs[len(rs)-1]
	T := numel(rs) / K
	out, E := int(q.t.ne[1]), int(q.t.ne[2])
	if int(q.t.ne[0]) != in || T > jitMoEMaxTok || K*T > 64*32 || (A != 1 && A != K) {
		return nil
	}
	if up != nil && (up.t._type != q.t._type || up.t.ne[0] != q.t.ne[0] || up.t.ne[1] != q.t.ne[1] || up.t.ne[2] != q.t.ne[2]) {
		return nil
	}
	if jitBaseOnly {
		return nil
	}
	// The plan's choice for this many tokens when the site was tuned
	// (jittune.go): ggml's kernel where it won; else jitMoEPick's guess.
	site := jitSite{In: in, Out: out, E: E, K: K, A1: A == 1, Gated: up != nil}
	v, base, planned := jitPlanned(site, T)
	if base {
		return nil
	}
	if !planned && up == nil && sw.w != nil && !jitTuningNow() {
		defer jitNoteSite(site, sw) // once its guess is built (jitdense.go)
	}
	// The route kernel records the real routings the tuner will time on,
	// while a training run profiles (jitProfile).
	prof := b.jitProfile()
	if !planned {
		var ok bool
		if v, ok = jitMoEPick(T, E, K, in, out, up != nil); !ok {
			return nil
		}
	} else if !v.fits(in, out) {
		return nil
	}
	aOne, gated := 0, 0
	if A == 1 {
		aOne = 1
	}
	if up != nil {
		gated = 1
	}
	k, err := b.JIT(jitMoESource(in, aOne == 1, gated == 1, false, v))
	if err != nil {
		jitMoEWarn(err)
		return nil
	}
	route := b.jitMoERoute(ti, E, K, T, prof)
	if route == nil {
		return nil
	}
	jitMoENodes.Add(1)
	shape := append(append([]int(nil), rs...), 1, out)
	inputs := append([]*tensor{tx, route, q}, keep...)
	if up != nil {
		inputs = append(inputs, up)
	}
	return b.op(engine.F32, shape, inputs, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xb := contig(ctx, C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(in), C.int64_t(A), C.int64_t(T)))
		srcs := []*C.struct_ggml_tensor{q.t, xb, route.t}
		if up != nil {
			srcs = append(srcs, up.t)
		}
		r := jitNode(ctx, k, JITLaunch{Grid: [3]int{out / v.rows(), E, v.zs(T)}, Block: [2]int{v.Warps * 32, 1}},
			C.GGML_TYPE_F32, [4]int64{int64(out), int64(K), int64(T), 1}, srcs)
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, r, m[0], m[1], m[2], m[3])
	})
}

// jitMoENodes and jitDenseNodes count the kernel's nodes made: a test's
// proof it ran.
var jitMoENodes, jitDenseNodes atomic.Int64

// JITNodes is the JIT's expert and dense product nodes made so far: a
// test's proof its kernels ran.
func JITNodes() int64 { return jitMoENodes.Load() + jitDenseNodes.Load() }

// GatherQuantGated is engine.GatedGatherer: the JIT kernel with GATED
// (MEMDOORLLM_GGML_JIT_MOE=1 and MEMDOORLLM_GGML_JIT_GATED=1), its gate and
// up weights read in one pass over each expert; nil otherwise.
func (b *Backend) GatherQuantGated(x, gw, gsc, gbi, uw, usc, ubi, idx engine.Tensor, groupSize, bits int) engine.Tensor {
	if envvar.Getenv("MEMDOORLLM_GGML_JIT_GATED") != "1" || !jitMoEOn() || !b.JITAvailable() {
		return nil
	}
	tx := as(x)
	if tx.shape[len(tx.shape)-3] != 1 {
		return nil
	}
	qg := b.packed(tx, as(gw), as(gsc), as(gbi), groupSize, bits)
	qu := b.packed(tx, as(uw), as(usc), as(ubi), groupSize, bits)
	return b.jitMoEGather(tx, as(idx), qg, qu, jitSiteWeight{}, as(gw), as(uw))
}

var jitMoEWarned bool

func jitMoEWarn(err error) {
	if !jitMoEWarned {
		jitMoEWarned = true
		fmt.Printf("ggml: the JIT expert kernel is off: %v\n", err)
	}
}
