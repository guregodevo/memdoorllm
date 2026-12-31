package engine

// HostTopK is the k highest of v, in no order, picked on the host. Between
// equal scores it takes what llama.cpp on a CPU takes: ggml's top-k is the C++ library's partial sort
// (GNU's: a heap of the first k, each later value taking the place of the
// heap's lowest when it is higher), and a tiny model has equal scores, a row
// no index head matches scoring exactly 0. The real model's 32 heads leave
// none to speak of; a device's top-k need not agree on them.
func HostTopK(v []float32, k int) []int {
	n := len(v)
	at := make([]int, n)
	for i := range at {
		at[i] = i
	}
	if k >= n {
		return at
	}
	less := func(a, b int) bool { return v[a] > v[b] } // the heap's order: its top is the lowest
	heap := at[:k]
	push := func(hole, top, val int) {
		for parent := (hole - 1) / 2; hole > top && less(heap[parent], val); parent = (hole - 1) / 2 {
			heap[hole] = heap[parent]
			hole = parent
		}
		heap[hole] = val
	}
	adjust := func(hole, val int) {
		top, child := hole, hole
		for child < (k-1)/2 {
			child = 2 * (child + 1)
			if less(heap[child], heap[child-1]) {
				child--
			}
			heap[hole] = heap[child]
			hole = child
		}
		if k&1 == 0 && child == (k-2)/2 {
			child = 2 * (child + 1)
			heap[hole] = heap[child-1]
			hole = child - 1
		}
		push(hole, top, val)
	}
	if k >= 2 {
		for parent := (k - 2) / 2; ; parent-- {
			adjust(parent, heap[parent])
			if parent == 0 {
				break
			}
		}
	}
	for i := k; i < n; i++ {
		if less(at[i], heap[0]) {
			val := at[i]
			at[i] = heap[0]
			adjust(0, val)
		}
	}
	return append([]int(nil), heap...)
}
