package kern

import "fmt"

// FragQ4 is a weight format the compiler owns: MLX's affine 4-bit weight
// (groups of 64 along the input, f16 scale and bias a group) laid out in the
// tensor cores' own order. For each slab of 16 rows and each group of 64
// inputs, lane l of a warp reads one 16-byte word: its 32 nibbles of the
// group's four m16n8k16 A fragments, so a warp's load is 512 contiguous
// bytes and no lane shuffles a value. A word's u32 j is k16 tile j of the
// group; in it, with g = l/4, t = l%4 and the tile's columns c:
//
//	bits  0, 16: a0 = row g,   c 2t, 2t+1
//	bits  4, 20: a1 = row g+8, c 2t, 2t+1
//	bits  8, 24: a2 = row g,   c 2t+8, 2t+9
//	bits 12, 28: a3 = row g+8, c 2t+8, 2t+9
//
// so (u >> 4i) & 0x000f000f | 0x64006400, less 1024 in each half, is the
// fragment register a_i as exact f16 integers. Scales and biases go per
// slab and group: 16 rows of (scale, bias) f16, the sums scaled in f32.
// 4.5 bits a weight, as the checkpoint: Q4_1's repack is 5.
type FragQ4 struct{}

// FragQ4Group is the group FragQ4 takes.
const FragQ4Group = 64

// RepackFragQ4 lays out an MLX 4-bit weight of N rows and K inputs (words
// [N][K/8], nibble j of word w being input 8w+j; scales and biases [N][K/64]
// as f16 bits) in FragQ4's order: the words [N/16][K/64][32 lanes][4] and
// the scale-bias pairs [N/16][K/64][16 rows][2].
func RepackFragQ4(words []uint32, scales, biases []uint16, N, K int) (w []uint32, sb []uint16, err error) {
	if N%16 != 0 || K%FragQ4Group != 0 {
		return nil, nil, fmt.Errorf("kern: FragQ4 takes rows by 16 and inputs by %d, not %dx%d", FragQ4Group, N, K)
	}
	if len(words) != N*K/8 || len(scales) != N*K/FragQ4Group || len(biases) != len(scales) {
		return nil, nil, fmt.Errorf("kern: FragQ4 of %dx%d: %d words, %d scales, %d biases", N, K, len(words), len(scales), len(biases))
	}
	nib := func(n, k int) uint32 { return words[n*(K/8)+k/8] >> (4 * uint(k%8)) & 0xf }
	G := K / FragQ4Group
	w = make([]uint32, N*K/8)
	sb = make([]uint16, N/16*G*32)
	for s := 0; s < N/16; s++ {
		for gr := 0; gr < G; gr++ {
			base := (s*G + gr) * 32 * 4
			for l := 0; l < 32; l++ {
				g, t := l/4, l%4
				for j := 0; j < 4; j++ {
					k0 := gr*FragQ4Group + 16*j
					var u uint32
					for i, rc := range [4][2]int{{g, 2 * t}, {g + 8, 2 * t}, {g, 2*t + 8}, {g + 8, 2*t + 8}} {
						n := s*16 + rc[0]
						u |= nib(n, k0+rc[1]) << (4 * uint(i))
						u |= nib(n, k0+rc[1]+1) << (4*uint(i) + 16)
					}
					w[base+l*4+j] = u
				}
			}
			for r := 0; r < 16; r++ {
				o := ((s*G+gr)*16 + r) * 2
				sb[o] = scales[(s*16+r)*G+gr]
				sb[o+1] = biases[(s*16+r)*G+gr]
			}
		}
	}
	return w, sb, nil
}
