//go:build ggml

package ggml

/*
#include "ggml-alloc.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"slices"
	"unsafe"

	"github.com/guregodevo/memdoorllm/envvar"
)

// A survivor (a result given a buffer of its own: a conversation's state
// or cache copied out of a batch) takes device memory in the driver's
// pages of 2 MiB, whatever its size. The 27B's delta net state of a layer
// is 3.0 MiB, so each took 4 MiB: 48 layers a conversation, 1,528 of them
// live after a burst at 40 slots, ~2 GB that no buffer of memdoorllm's held
// and the device ran out of (performance.md finding 383). Survivors of one
// size from slabPieceMin to slabPieceMax that are not whole pages are
// instead pieces of a slab: one buffer of slabBytes, cut in pieces of that
// size. MEMDOORLLM_GGML_SLABS=0: a buffer each, as before.
const (
	slabBytes    = 64 << 20
	slabPieceMin = 1 << 20
	slabPieceMax = 16 << 20
	devPage      = 2 << 20
	slabAlign    = 256
)

var slabsOn = envvar.Getenv("MEMDOORLLM_GGML_SLABS") != "0"

// slab is one buffer cut in n pieces of one size; free holds the pieces no
// survivor has.
type slab struct {
	key    ownKey
	buf    C.ggml_backend_buffer_t
	base   unsafe.Pointer
	stride uintptr
	free   []int
	n      int
}

// slabs are the slabs with a piece in use, by buffer type and piece size.
// Guarded by memMu.
var slabs = map[ownKey][]*slab{}

// slabbed reports whether a survivor of size is a piece of a slab.
func slabbed(size C.size_t) bool {
	return slabsOn && size >= slabPieceMin && size < slabPieceMax && size%devPage != 0
}

// takeSurvivor is the memory for a survivor of size: a buffer of its own
// (s nil) or piece i of slab s, at addr. buf is nil when the device has no
// room. Called with memMu held.
func (b *Backend) takeSurvivor(size C.size_t) (buf C.ggml_backend_buffer_t, addr unsafe.Pointer, s *slab, i int) {
	if !slabbed(size) {
		buf = b.takeOwned(b.buft, size)
		if buf == nil {
			return nil, nil, nil, 0
		}
		return buf, C.ggml_backend_buffer_get_base(buf), nil, 0
	}
	k := ownKey{b.buft, size}
	// The fullest slab with a free piece: the pieces gather in few slabs, so
	// that the others empty and are given back.
	for _, c := range slabs[k] {
		if len(c.free) > 0 && (s == nil || len(c.free) < len(s.free)) {
			s = c
		}
	}
	if s == nil {
		stride := (uintptr(size) + slabAlign - 1) &^ (slabAlign - 1)
		n := int(slabBytes / stride)
		sb := b.takeOwned(b.buft, C.size_t(uintptr(n)*stride))
		if sb == nil {
			return nil, nil, nil, 0
		}
		s = &slab{key: k, buf: sb, base: C.ggml_backend_buffer_get_base(sb), stride: stride, n: n}
		for j := n - 1; j >= 0; j-- {
			s.free = append(s.free, j)
		}
		slabs[k] = append(slabs[k], s)
	}
	i = s.free[len(s.free)-1]
	s.free = s.free[:len(s.free)-1]
	return s.buf, unsafe.Add(s.base, uintptr(i)*s.stride), s, i
}

// giveSurvivor gives back what takeSurvivor gave: a slab whose last piece
// comes back goes to the kept buffers (giveOwned). Called with memMu held.
func giveSurvivor(buf C.ggml_backend_buffer_t, s *slab, i int) {
	if s == nil {
		giveOwned(buf)
		return
	}
	s.free = append(s.free, i)
	if len(s.free) < s.n {
		return
	}
	l := slabs[s.key]
	if j := slices.Index(l, s); j >= 0 {
		l = slices.Delete(l, j, j+1)
	}
	if len(l) == 0 {
		delete(slabs, s.key)
	} else {
		slabs[s.key] = l
	}
	giveOwned(s.buf)
}
