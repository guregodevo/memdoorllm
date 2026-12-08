// memdoorllm: Q4_1, 8 blocks of 32 values a unit, x = d*q + m: d*sum(q*y) on the MMA, plus m*sum(y) from the src1 sums (DS4).
// Byte i of a block holds value i in its low nibble and value i + 16 in its high one, so the lane's 4 bytes at 4t are
// its values [4t, 4t + 4) (lo) and [16 + 4t, 16 + 4t + 4) (hi).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q4_1(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int   lo[2];
        int   hi[2];
        float d[2];
        float m[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q4_1 * bx = (const block_q4_1 *) x[r] + s;
            const int q = get_int_b4(bx->qs, t);
            lo[r] = q & 0x0F0F0F0F;
            hi[r] = (q >> 4) & 0x0F0F0F0F;
            const float2 dm = __half22float2(bx->dm);
            d[r] = dm.x;
            m[r] = dm.y;
        }
        mmq_few_mma_add<GGML_TYPE_Q4_1>(lo, hi, d, yf, s, sum);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum[c][0] += m[0] * sm.x;
            sum[c][1] += m[0] * sm.y;
            sum[c][2] += m[1] * sm.x;
            sum[c][3] += m[1] * sm.y;
        }
    }
}
