//go:build ggml

package ggml

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
)

// The JIT matrix-vector product over MLX's own 4-bit layout: a decode
// step's few rows times a weight read as the checkpoint stores it, packed
// words [out, in/8] (element 8i+j at bits 4j of word i) and f16 scales and
// biases a group of 64 [out, in/64]: 4.5 bits a weight, where ggml's Q4_1
// repack keeps a scale and a minimum every 32 (5 bits) and its kernel
// rounds the rows to 8 bits first (quantize_q8_1). Mistral-7B at one
// stream on an RTX 5090: ggml's Q4_1 matvecs were 3.0 ms of a 4.15 ms step,
// at 73 to 81% of the card's bandwidth.
//
// A warp makes ROWS outputs for M rows of x: each lane takes 16 bytes (32
// weights, half a group) of each of its ROWS rows at a time, every 32nd
// chunk of the row, and takes the dot with x in f32: s*Σq·x + b*Σx. Its
// loads run DEPTH chunks ahead of its sums, in a ring of registers, and
// the first DEPTH are issued before the wait for the kernel before (the
// weights are never written by it): a loop of loads is bound by their
// latency (cuda-kernel skill). Each word is made floats once for the M
// rows, its nibbles exactly by their bits (0x4B000000|q is 2^23+q).
const jitGEMVBody = `
#define CHUNKS (IN / 32)
#define GROUPS (IN / 64)
#define ITERS ((CHUNKS + 31) / 32)
typedef unsigned int u32;
static __device__ __forceinline__ float mdj_h2f(unsigned short h) {
	float f;
	asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
	return f;
}
static __device__ __forceinline__ uint4 mdj_ldw(const uint4 * p) {
	uint4 r;
	asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
	return r;
}
static __device__ __forceinline__ unsigned short mdj_ldh(const unsigned short * p) {
	unsigned short r;
	asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(r) : "l"(p));
	return r;
}
static __device__ __forceinline__ float mdj_nib(u32 w, int j) {
	return __int_as_float(0x4B000000u | ((w >> (4 * j)) & 15u)) - 8388608.f;
}
static __device__ __forceinline__ u32 mdj_word(const uint4 & q, int i) {
	return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w;
}
// One chunk c of the lane's ROWS rows into acc: s*Σq·x + b*Σx for each row
// of x.
static __device__ __forceinline__ void mdj_chunk(float (&acc)[ROWS][M], const uint4 (&q)[ROWS], const unsigned short (&sh)[ROWS],
		const unsigned short (&bh)[ROWS], const float * X, int c) {
	float d[ROWS][M], xs[M];
#pragma unroll
	for (int m = 0; m < M; m++) {
		xs[m] = 0.f;
#pragma unroll
		for (int r = 0; r < ROWS; r++) d[r][m] = 0.f;
	}
#pragma unroll
	for (int i = 0; i < 4; i++) {
		float f[ROWS][8];
#pragma unroll
		for (int r = 0; r < ROWS; r++)
#pragma unroll
			for (int j = 0; j < 8; j++) f[r][j] = mdj_nib(mdj_word(q[r], i), j);
#pragma unroll
		for (int m = 0; m < M; m++) {
			const float4 * xp = (const float4 *) (X + (size_t) m * IN) + c * 8 + 2 * i;
			const float4 xa = xp[0], xb = xp[1];
			xs[m] += ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
			for (int r = 0; r < ROWS; r++) {
				float v = d[r][m];
				v = fmaf(f[r][0], xa.x, v);
				v = fmaf(f[r][1], xa.y, v);
				v = fmaf(f[r][2], xa.z, v);
				v = fmaf(f[r][3], xa.w, v);
				v = fmaf(f[r][4], xb.x, v);
				v = fmaf(f[r][5], xb.y, v);
				v = fmaf(f[r][6], xb.z, v);
				d[r][m] = fmaf(f[r][7], xb.w, v);
			}
		}
	}
#pragma unroll
	for (int r = 0; r < ROWS; r++) {
		const float s = mdj_h2f(sh[r]), b = mdj_h2f(bh[r]);
#pragma unroll
		for (int m = 0; m < M; m++) acc[r][m] = fmaf(s, d[r][m], fmaf(b, xs[m], acc[r][m]));
	}
}
#define RING (DEPTH < ITERS ? DEPTH : ITERS)
extern "C" __global__ void __launch_bounds__(WARPS * 32) mdj_gemv(const mdj_args a) {
	const int lane = threadIdx.x & 31;
	const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * ROWS;
	if (row0 >= OUT) {
		MDJ_WAIT();
		MDJ_LAUNCH_NEXT();
		return;
	}
	const uint4 * W = (const uint4 *) a.src[0] + (size_t) row0 * CHUNKS;
	const unsigned short * S = (const unsigned short *) a.src[1] + (size_t) row0 * GROUPS;
	const unsigned short * B = (const unsigned short *) a.src[2] + (size_t) row0 * GROUPS;
	const float * X = (const float *) a.src[3];
	uint4 q[RING][ROWS];
	unsigned short sh[RING][ROWS], bh[RING][ROWS];
	// Chunk it's loads into slot it % RING; a lane past the row's chunks
	// reads its last one and drops it.
#define MDJ_LOAD(it) { \
		const int c_ = min((it) * 32 + lane, CHUNKS - 1); \
		_Pragma("unroll") for (int r = 0; r < ROWS; r++) { \
			q[(it) % RING][r] = mdj_ldw(W + r * CHUNKS + c_); \
			sh[(it) % RING][r] = mdj_ldh(S + r * GROUPS + (c_ >> 1)); \
			bh[(it) % RING][r] = mdj_ldh(B + r * GROUPS + (c_ >> 1)); \
		} }
#pragma unroll
	for (int it = 0; it < RING; it++) MDJ_LOAD(it)
	float acc[ROWS][M];
#pragma unroll
	for (int r = 0; r < ROWS; r++)
#pragma unroll
		for (int m = 0; m < M; m++) acc[r][m] = 0.f;
	MDJ_WAIT();
	MDJ_LAUNCH_NEXT();
#pragma unroll
	for (int it = 0; it < ITERS; it++) {
		uint4 qc[ROWS];
		unsigned short sc[ROWS], bc[ROWS];
#pragma unroll
		for (int r = 0; r < ROWS; r++) {
			qc[r] = q[it % RING][r];
			sc[r] = sh[it % RING][r];
			bc[r] = bh[it % RING][r];
		}
		if (it + RING < ITERS) MDJ_LOAD(it + RING)
		if (it * 32 + lane < CHUNKS) mdj_chunk(acc, qc, sc, bc, X, it * 32 + lane);
	}
	float * Y = (float *) a.dst;
#pragma unroll
	for (int r = 0; r < ROWS; r++)
#pragma unroll
		for (int m = 0; m < M; m++) {
			const float v = mdj_warp_sum(acc[r][m]);
			if (lane == 0) Y[(size_t) m * OUT + row0 + r] = v;
		}
}
`

// jitGEMVVariant is a launch shape of the kernel: warps a block, output
// rows a warp, chunks loaded ahead of the sums (past the row's chunks: all
// of them, before the wait).
type jitGEMVVariant struct{ Warps, Rows, Depth int }

func (v jitGEMVVariant) String() string {
	return fmt.Sprintf("w%d r%d d%d", v.Warps, v.Rows, v.Depth)
}

// jitGEMVVariants are the shapes the tuner tries: a ring of at most 16
// chunks (64 registers of weights).
var jitGEMVVariants = func() []jitGEMVVariant {
	var vs []jitGEMVVariant
	for _, w := range []int{2, 4, 8} {
		for _, r := range []int{1, 2, 4} {
			for _, d := range []int{1, 2, 4, 8, 16} {
				if d*r <= 16 {
					vs = append(vs, jitGEMVVariant{w, r, d})
				}
			}
		}
	}
	return vs
}()

// JITGEMV is x [..., M, in] (F32) times the MLX 4-bit weight w [out, in/8]
// (U32) with f16 scales and biases sc, bi [out, in/64], transposed: [..., M,
// out] F32, on the JIT kernel of variant v. An error when the shape does
// not fit (in a multiple of 64, out of the variant's rows a warp).
func (b *Backend) JITGEMV(x, w, sc, bi engine.Tensor, v jitGEMVVariant) (engine.Tensor, error) {
	tx, tw := as(x), as(w)
	nx := len(tx.shape)
	in, out := tx.shape[nx-1], tw.shape[0]
	M := numel(tx.shape) / in
	if in%64 != 0 || tw.shape[1]*8 != in || out%v.Rows != 0 || M < 1 || M > 8 {
		return nil, fmt.Errorf("ggml: no JIT matvec for x %v, w %v, %v", tx.shape, tw.shape, v)
	}
	k, err := b.JIT(JITSource{Name: "mdj_gemv", Body: jitGEMVBody, Defines: map[string]int{
		"IN": in, "OUT": out, "M": M, "WARPS": v.Warps, "ROWS": v.Rows, "DEPTH": v.Depth,
	}})
	if err != nil {
		return nil, err
	}
	perBlock := v.Warps * v.Rows
	shape := append(append([]int(nil), tx.shape[:nx-1]...), out)
	return b.JITRun(k, JITLaunch{Grid: [3]int{(out + perBlock - 1) / perBlock, 1, 1}, Block: [2]int{v.Warps * 32, 1}},
		engine.F32, shape, w, sc, bi, x), nil
}
