//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
)

// The JIT few-row product: x [M, in] (F32, M up to 40) times a Q4_1 weight
// [out, in] as ggml holds it on the device (blocks of 32: f16 d and m, then
// 16 bytes, value j in the low nibble of byte j and value j+16 in its high
// nibble), on the int8 tensor cores. A decode step of a few conversations
// reads every weight once for all its rows; at 20 rows ggml's few-row
// product read Qwen3.8-27B's weights at 66% of an RTX 5090's bandwidth
// where its one-row product reached 88% (finding 378).
//
// mdj_fewq rounds x to int8 a block of 32, as ggml's q8_1 does (d = the
// block's largest |x| / 127), keeping d and the block's sum of x in f32,
// in the layout mdj_few reads: MP rows of int8 (M padded to a multiple of
// 8 with zeros), then MP rows of KB (d, sum) pairs.
//
// mdj_few: a warp makes RT tiles of 16 output rows over its share of the
// k-blocks (WARPS warps a block share the rows and split the k-blocks; the
// block sums them in warp order, so a result's bits do not change between
// runs). For one k-block of 32, a lane's mma.m16n8k32 A fragment is rows g
// and g+8, k 4t..4t+3 and 16+4t..16+4t+3: in Q4_1 that is one word of the
// block's bytes, qs[4t..4t+3], its low nibbles and its high ones. The int32
// dot of each 16x8 tile is d*dx*dot + m*sum(x) in f32. A lane loads U
// k-blocks of its rows ahead of its products; the first U before waiting
// on the kernel before (the weights are not written by it).
const jitFewBody = `
#define KB (IN / 32)
#define NG ((M + 7) / 8)
#define MP (NG * 8)
#define XB_OFF ((size_t) MP * IN + (size_t) MP * KB * 8)
#define XD_OFF (XB_OFF + (size_t) MP * IN)
#define ROWB (RT * 16)
#define KPW ((KB + WARPS - 1) / WARPS)
typedef unsigned int u32;
static __device__ __forceinline__ u32 mdj_ld32nc(const void * p) {
	u32 r;
	asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
	return r;
}
static __device__ __forceinline__ float mdj_lo(u32 h2) {
	float f;
	asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, l; }" : "=f"(f) : "r"(h2));
	return f;
}
static __device__ __forceinline__ float mdj_hi(u32 h2) {
	float f;
	asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.f32.f16 %0, h; }" : "=f"(f) : "r"(h2));
	return f;
}
static __device__ __forceinline__ float mdj_warp_max(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
	return v;
}

extern "C" __global__ void __launch_bounds__(256) mdj_fewq(const mdj_args a) {
	const int lane = threadIdx.x & 31;
	const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
	MDJ_WAIT();
	MDJ_LAUNCH_NEXT();
	if (wid >= MP * KB) return;
	const int m = wid / KB, kb = wid % KB;
	float v = 0.f;
	if (m < M) v = ((const float *) (a.src[0] + (size_t) m * a.nb[0][1]))[kb * 32 + lane];
	const float amax = mdj_warp_max(fabsf(v));
	const float s = mdj_warp_sum(v);
	const float d = amax / 127.f;
	const int q = amax > 0.f ? __float2int_rn(v / d) : 0;
	signed char * X8 = (signed char *) a.dst;
	X8[(size_t) m * IN + kb * 32 + lane] = (signed char) q;
	if (lane == 0) {
		float2 * XS = (float2 *) (a.dst + (size_t) MP * IN);
		float2 ds;
		ds.x = d;
		ds.y = s;
		XS[(size_t) m * KB + kb] = ds;
	}
	// The same in the order of mdj_few2's fragments: for k-block kb and
	// group n, lane (g, t) reads its B fragment (row n*8+g, bytes 4t.. and
	// 16+4t..) as one uint2 of XB and the scale and sum of columns 2t and
	// 2t+1 as one float4 of XD.
	const int n = m / 8, gg = m % 8;
	unsigned char * XB = (unsigned char *) a.dst + XB_OFF;
	const int tt = (lane & 15) >> 2;
	XB[((size_t) (kb * NG + n) * 32 + gg * 4 + tt) * 8 + (lane >> 4) * 4 + (lane & 3)] = (unsigned char) (signed char) q;
	if (lane < 8) {
		float2 * XD = (float2 *) (a.dst + XD_OFF);
		float2 ds;
		ds.x = d;
		ds.y = s;
		XD[((size_t) (kb * NG + n) * 32 + lane * 4 + gg / 2) * 2 + (gg & 1)] = ds;
	}
}

// mdj_few is compiled only where its sums fit static shared memory (48
// KiB): the source is one for every kernel, and a staged variant of RT 4 at
// 40 rows made it 80 KiB, which failed the module (ptxas).
#if WARPS * RT * NG * 4 * 32 * 4 <= 49152
extern "C" __global__ void __launch_bounds__(WARPS * 32) mdj_few(const mdj_args a) {
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int g = lane >> 2, t = lane & 3;
	const int row0 = blockIdx.x * ROWB;
	const char * W = a.src[0];
	const mdj_i64 rs = a.nb[0][1];
	const signed char * X8 = (const signed char *) a.src[1];
	const float2 * XS = (const float2 *) (a.src[1] + (size_t) MP * IN);
	const int kb0 = warp * KPW;
	const int kb1 = min(KB, kb0 + KPW);
	// The lane's rows: tile r, half h (rows g and g+8), clamped to the last
	// row (its products are not written).
	const char * wr[RT][2];
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int h = 0; h < 2; h++) wr[r][h] = W + (size_t) min(row0 + r * 16 + g + 8 * h, OUT - 1) * rs;
	u32 wq[U][RT][2], wdm[U][RT][2];
#define MDJ_FEW_LOAD(kb, s) { \
		_Pragma("unroll") for (int r = 0; r < RT; r++) \
		_Pragma("unroll") for (int h = 0; h < 2; h++) { \
			const char * p_ = wr[r][h] + (size_t) (kb) * 20; \
			wdm[s][r][h] = mdj_ld32nc(p_); \
			wq[s][r][h] = mdj_ld32nc(p_ + 4 + 4 * t); \
		} }
#pragma unroll
	for (int i = 0; i < U; i++)
		if (kb0 + i < kb1) MDJ_FEW_LOAD(kb0 + i, i)
	float acc[RT][NG][4];
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) acc[r][n][i] = 0.f;
	MDJ_WAIT();
	MDJ_LAUNCH_NEXT();
	for (int base = kb0; base < kb1; base += U) {
#pragma unroll
		for (int s = 0; s < U; s++) {
			const int kb = base + s;
			if (kb >= kb1) break;
			u32 q[RT][2], dm[RT][2];
#pragma unroll
			for (int r = 0; r < RT; r++)
#pragma unroll
				for (int h = 0; h < 2; h++) {
					q[r][h] = wq[s][r][h];
					dm[r][h] = wdm[s][r][h];
				}
			if (kb + U < kb1) MDJ_FEW_LOAD(kb + U, s)
			u32 b0[NG], b1[NG];
			float2 s0[NG], s1[NG];
#pragma unroll
			for (int n = 0; n < NG; n++) {
				const u32 * xb = (const u32 *) (X8 + (size_t) (n * 8 + g) * IN + kb * 32);
				b0[n] = xb[t];
				b1[n] = xb[4 + t];
				s0[n] = XS[(size_t) (n * 8 + 2 * t) * KB + kb];
				s1[n] = XS[(size_t) (n * 8 + 2 * t + 1) * KB + kb];
			}
#pragma unroll
			for (int r = 0; r < RT; r++) {
				const u32 a0 = q[r][0] & 0x0F0F0F0Fu, a1 = q[r][1] & 0x0F0F0F0Fu;
				const u32 a2 = (q[r][0] >> 4) & 0x0F0F0F0Fu, a3 = (q[r][1] >> 4) & 0x0F0F0F0Fu;
				const float dg = mdj_lo(dm[r][0]), mg = mdj_hi(dm[r][0]);
				const float d8 = mdj_lo(dm[r][1]), m8 = mdj_hi(dm[r][1]);
#pragma unroll
				for (int n = 0; n < NG; n++) {
					int c0, c1, c2, c3;
					asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
						: "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
						: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[n]), "r"(b1[n]), "r"(0));
					acc[r][n][0] = fmaf((float) c0, dg * s0[n].x, fmaf(mg, s0[n].y, acc[r][n][0]));
					acc[r][n][1] = fmaf((float) c1, dg * s1[n].x, fmaf(mg, s1[n].y, acc[r][n][1]));
					acc[r][n][2] = fmaf((float) c2, d8 * s0[n].x, fmaf(m8, s0[n].y, acc[r][n][2]));
					acc[r][n][3] = fmaf((float) c3, d8 * s1[n].x, fmaf(m8, s1[n].y, acc[r][n][3]));
				}
			}
		}
	}
	float * Y = (float *) a.dst;
#if WARPS > 1
	__shared__ float red[WARPS][RT][NG][4][32];
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) red[warp][r][n][i][lane] = acc[r][n][i];
	__syncthreads();
	if (warp != 0) return;
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) {
				float v = red[0][r][n][i][lane];
#pragma unroll
				for (int w = 1; w < WARPS; w++) v += red[w][r][n][i][lane];
				acc[r][n][i] = v;
			}
#endif
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) {
				const int col = n * 8 + 2 * t + (i & 1);
				const int row = row0 + r * 16 + g + 8 * (i >> 1);
				if (col < M && row < OUT) Y[(size_t) col * OUT + row] = acc[r][n][i];
			}
}
#endif
// mdj_few2 is mdj_few with the weights staged in shared memory: a warp
// copies its tiles' rows KS k-blocks (KS*20 bytes, aligned 16-byte pieces)
// at a time with cp.async into a ring of S stages, every byte of a 32-byte
// sector used, and reads its fragments from there.
// KS k-blocks a stage (4, 8 or 16: 80 to 320 bytes of a row); past 4 a row
// is padded by 16 bytes, which keeps the 8 rows of a load on 8 groups of
// banks (a stride of 44 or 84 words).
#define SROW (KS * 20 + (KS > 4 ? 16 : 0))
#define RPIECES (KS * 5 / 4)
#define STAGE (RT * 16 * SROW)
#define NGRP (KB / KS)
#define GPW ((NGRP + WARPS - 1) / WARPS)
#define PIECES (RT * 16 * RPIECES)
extern "C" __global__ void __launch_bounds__(WARPS * 32) mdj_few2(const mdj_args a) {
	extern __shared__ __align__(16) unsigned char mdj_sm[];
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int g = lane >> 2, t = lane & 3;
	const int row0 = blockIdx.x * ROWB;
	const char * W = a.src[0];
	const mdj_i64 rs = a.nb[0][1];
	const signed char * X8 = (const signed char *) a.src[1];
	const float2 * XS = (const float2 *) (a.src[1] + (size_t) MP * IN);
	unsigned char * ring = mdj_sm + (size_t) warp * S * STAGE;
	const int gr0 = warp * GPW;
	const int gr1 = min(NGRP, gr0 + GPW);
	// Group gr of k-blocks into stage slot: the lane's pieces of the tiles'
	// rows (clamped to the last row).
#define MDJ_FEW2_ISSUE(gr, slot) { \
		_Pragma("unroll") for (int p_ = lane; p_ < PIECES; p_ += 32) { \
			const int r_ = p_ / RPIECES, c_ = p_ % RPIECES; \
			const char * src_ = W + (size_t) min(row0 + r_, OUT - 1) * rs + (size_t) (gr) * (KS * 20) + c_ * 16; \
			unsigned dst_; \
			asm("{ .reg .u64 s_; cvta.to.shared.u64 s_, %1; cvt.u32.u64 %0, s_; }" : "=r"(dst_) : "l"(ring + (slot) * STAGE + r_ * SROW + c_ * 16)); \
			asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_), "l"(src_)); \
		} }
#pragma unroll
	for (int i = 0; i < S - 1; i++) {
		if (gr0 + i < gr1) MDJ_FEW2_ISSUE(gr0 + i, i)
		asm volatile("cp.async.commit_group;");
	}
	float acc[RT][NG][4];
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) acc[r][n][i] = 0.f;
	MDJ_WAIT();
	MDJ_LAUNCH_NEXT();
	// x for the next k-block, loaded one k-block ahead of its products.
	const uint2 * XB2 = (const uint2 *) (a.src[1] + XB_OFF);
	const float4 * XD4 = (const float4 *) (a.src[1] + XD_OFF);
	uint2 nb[NG];
	float4 nd[NG];
#pragma unroll
	for (int n = 0; n < NG; n++)
		if (gr0 < gr1) {
			nb[n] = XB2[((size_t) gr0 * KS * NG + n) * 32 + lane];
			nd[n] = XD4[((size_t) gr0 * KS * NG + n) * 32 + lane];
		}
	for (int gr = gr0; gr < gr1; gr++) {
		const int i = gr - gr0;
		if (gr + S - 1 < gr1) MDJ_FEW2_ISSUE(gr + S - 1, (i + S - 1) % S)
		asm volatile("cp.async.commit_group;");
		asm volatile("cp.async.wait_group %0;" :: "n"(S - 1));
		__syncwarp();
		const unsigned char * st = ring + (i % S) * STAGE;
#pragma unroll
		for (int kk = 0; kk < KS; kk++) {
			const int kb = gr * KS + kk;
			u32 b0[NG], b1[NG];
			float2 s0[NG], s1[NG];
#pragma unroll
			for (int n = 0; n < NG; n++) {
#if ABL == 1
				b0[n] = 0x01010101u * (kb + n);
				b1[n] = 0x01010101u * (kb + n + 1);
				s0[n] = make_float2(1.f, 0.5f);
				s1[n] = make_float2(0.5f, 1.f);
#else
				b0[n] = nb[n].x;
				b1[n] = nb[n].y;
				s0[n] = make_float2(nd[n].x, nd[n].y);
				s1[n] = make_float2(nd[n].z, nd[n].w);
				if (kb + 1 < gr1 * KS) {
					nb[n] = XB2[((size_t) (kb + 1) * NG + n) * 32 + lane];
					nd[n] = XD4[((size_t) (kb + 1) * NG + n) * 32 + lane];
				}
#endif
			}
#pragma unroll
			for (int r = 0; r < RT; r++) {
				const unsigned char * p0 = st + (r * 16 + g) * SROW + kk * 20;
				const unsigned char * p1 = p0 + 8 * SROW;
				const u32 q0 = *(const u32 *) (p0 + 4 + 4 * t), q1 = *(const u32 *) (p1 + 4 + 4 * t);
				const u32 dm0 = *(const u32 *) p0, dm1 = *(const u32 *) p1;
				const u32 a0 = q0 & 0x0F0F0F0Fu, a1 = q1 & 0x0F0F0F0Fu;
				const u32 a2 = (q0 >> 4) & 0x0F0F0F0Fu, a3 = (q1 >> 4) & 0x0F0F0F0Fu;
				const float dg = mdj_lo(dm0), mg = mdj_hi(dm0);
				const float d8 = mdj_lo(dm1), m8 = mdj_hi(dm1);
#if ABL == 2
				acc[r][0][0] += __int_as_float((a0 ^ a1 ^ a2 ^ a3 ^ dm0 ^ dm1) & 0x3FFFFFu);
				continue;
#endif
#pragma unroll
				for (int n = 0; n < NG; n++) {
					int c0, c1, c2, c3;
					asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
						: "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
						: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[n]), "r"(b1[n]), "r"(0));
					acc[r][n][0] = fmaf((float) c0, dg * s0[n].x, fmaf(mg, s0[n].y, acc[r][n][0]));
					acc[r][n][1] = fmaf((float) c1, dg * s1[n].x, fmaf(mg, s1[n].y, acc[r][n][1]));
					acc[r][n][2] = fmaf((float) c2, d8 * s0[n].x, fmaf(m8, s0[n].y, acc[r][n][2]));
					acc[r][n][3] = fmaf((float) c3, d8 * s1[n].x, fmaf(m8, s1[n].y, acc[r][n][3]));
				}
			}
		}
		__syncwarp();
	}
	asm volatile("cp.async.wait_group 0;");
	__syncthreads();
	float * Y = (float *) a.dst;
#if WARPS > 1
	// The ring is free now: the warps' sums meet there.
	float * red = (float *) mdj_sm;
#define MDJ_RED(w, r, n, i) red[((((w) * RT + (r)) * NG + (n)) * 4 + (i)) * 32 + lane]
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) MDJ_RED(warp, r, n, i) = acc[r][n][i];
	__syncthreads();
	if (warp != 0) return;
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) {
				float v = MDJ_RED(0, r, n, i);
#pragma unroll
				for (int w = 1; w < WARPS; w++) v += MDJ_RED(w, r, n, i);
				acc[r][n][i] = v;
			}
#endif
#pragma unroll
	for (int r = 0; r < RT; r++)
#pragma unroll
		for (int n = 0; n < NG; n++)
#pragma unroll
			for (int i = 0; i < 4; i++) {
				const int col = n * 8 + 2 * t + (i & 1);
				const int row = row0 + r * 16 + g + 8 * (i >> 1);
				if (col < M && row < OUT) Y[(size_t) col * OUT + row] = acc[r][n][i];
			}
}
`

// jitFewVariant is a launch shape (Abl, for timing only, takes a part out
// of mdj_few2: 1 the reads of x, 2 the products): warps a block (splitting the k-blocks),
// tiles of 16 rows a warp, and either k-blocks loaded ahead into registers
// (mdj_few, S 0) or S stages of 4 k-blocks in shared memory (mdj_few2).
type jitFewVariant struct{ Warps, RT, U, S, KS, Abl int }

func (v jitFewVariant) String() string {
	if v.S > 0 {
		return fmt.Sprintf("few2 w%d t%d s%d k%d", v.Warps, v.RT, v.S, v.ks())
	}
	return fmt.Sprintf("few w%d t%d u%d", v.Warps, v.RT, v.U)
}

// shared is the dynamic shared memory of mdj_few2: each warp's ring, which
// the warps' sums reuse.
func (v jitFewVariant) shared(M int) int {
	if v.S == 0 {
		return 0
	}
	ring := v.Warps * v.S * v.RT * 16 * v.srow()
	red := v.Warps * v.RT * (M + 7) / 8 * 4 * 32 * 4
	return max(ring, red)
}

func (v jitFewVariant) ks() int { return max(v.KS, 4) }

// srow is a staged row's bytes: KS k-blocks, padded past 4.
func (v jitFewVariant) srow() int {
	if v.ks() > 4 {
		return v.ks()*20 + 16
	}
	return 80
}

// jitFewVariants are the shapes a tuner tries.
var jitFewVariants = func() []jitFewVariant {
	var vs []jitFewVariant
	for _, w := range []int{1, 2, 4, 8} {
		for _, rt := range []int{1, 2, 4} {
			for _, u := range []int{2, 4, 8} {
				if rt <= 2 { // mdj_few's sums meet in static shared memory: 48 KiB
					vs = append(vs, jitFewVariant{w, rt, u, 0, 0, 0})
				}
			}
			for _, ks := range []int{4, 8, 16} {
				for _, st := range []int{2, 3, 4, 6} {
					if v := (jitFewVariant{w, rt, 0, st, ks, 0}); v.shared(jitFewMaxRows) <= 96<<10 {
						vs = append(vs, v)
					}
				}
			}
		}
	}
	return vs
}()

// jitFewMaxRows is the most rows of x the kernel takes (its column groups
// are unrolled).
const jitFewMaxRows = 40

// JITFew is x [..., M, in] (F32) times the 4-bit affine weight w (with its
// scales and biases, as QuantMatmul takes it) transposed, [..., M, out]
// F32, on the few-row kernel of variant v over the weight's Q4_1 device
// copy. An error when it does not fit: not 4 bits in groups of a multiple
// of 32, M past jitFewMaxRows, in not a multiple of 32.
func (b *Backend) JITFew(x, w, sc, bi engine.Tensor, groupSize, bits int, v jitFewVariant) (engine.Tensor, error) {
	if !b.JITAvailable() {
		return nil, fmt.Errorf("ggml: no JIT kernels here")
	}
	tx, tw := as(x), as(w)
	nx := len(tx.shape)
	in := tx.shape[nx-1]
	M := numel(tx.shape) / in
	if bits != 4 || groupSize%32 != 0 || in%32 != 0 || M < 1 || M > jitFewMaxRows {
		return nil, fmt.Errorf("ggml: no few-row kernel for x %v, %d bits, groups of %d", tx.shape, bits, groupSize)
	}
	q := b.packed(tx, tw, as(sc), as(bi), groupSize, bits)
	if q.t._type != C.GGML_TYPE_Q4_1 || q.offCols > 0 || q.t.ne[2] != 1 || int(q.t.ne[0]) != in {
		return nil, fmt.Errorf("ggml: no few-row kernel for this weight's device form")
	}
	out := int(q.t.ne[1])
	if v.S > 0 && in%(32*v.ks()) != 0 {
		return nil, fmt.Errorf("ggml: the staged few-row kernel wants in a multiple of %d, not %d", 32*v.ks(), in)
	}
	defs := map[string]int{"IN": in, "OUT": out, "M": M, "WARPS": v.Warps, "RT": v.RT, "U": max(v.U, 1), "S": max(v.S, 1), "KS": v.ks(), "ABL": v.Abl}
	kq, err := b.JIT(JITSource{Name: "mdj_fewq", Body: jitFewBody, Defines: defs})
	if err != nil {
		return nil, err
	}
	name := "mdj_few"
	if v.S > 0 {
		name = "mdj_few2"
	}
	km, err := b.JIT(JITSource{Name: name, Body: jitFewBody, Defines: defs})
	if err != nil {
		return nil, err
	}
	shape := append(append([]int(nil), tx.shape[:nx-1]...), out)
	return b.jitFewNode(tx, q, kq, km, in, out, M, v, shape), nil
}

// jitFewNode is the two nodes: x rounded to int8 (mdj_fewq), then the
// product (mdj_few).
func (b *Backend) jitFewNode(tx, q *tensor, kq, km *JITKernel, in, out, M int, v jitFewVariant, shape []int) engine.Tensor {
	KB, MP := in/32, (M+7)/8*8
	bytes := int64(4*MP*in + MP*KB*8) // X8, XS, XB (as X8), XD (2× X8)
	return b.op(engine.F32, shape, []*tensor{tx, q}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xb := contig(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(in), C.int64_t(M)))
		xq := jitNode(ctx, kq, JITLaunch{Grid: [3]int{(MP*KB + 7) / 8, 1, 1}, Block: [2]int{256, 1}},
			C.GGML_TYPE_I8, [4]int64{bytes, 1, 1, 1}, []*C.struct_ggml_tensor{xb})
		rows := v.RT * 16
		r := jitNode(ctx, km, JITLaunch{Grid: [3]int{(out + rows - 1) / rows, 1, 1}, Block: [2]int{v.Warps * 32, 1}, Shared: v.shared(M)},
			C.GGML_TYPE_F32, [4]int64{int64(out), int64(M), 1, 1}, []*C.struct_ggml_tensor{q.t, xq})
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, r, m[0], m[1], m[2], m[3])
	})
}
