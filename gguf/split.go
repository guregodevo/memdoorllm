package gguf

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
)

// Set is a model's GGUF files read as one: llama.cpp splits a large model into
// NAME-00001-of-0000N.gguf shards, the first holding the metadata (and often
// no tensor), each tensor whole in one shard. A model in one file is a set of
// one. The methods are File's.
type Set struct {
	files []*File
	where map[string]*File
	names []string // in shard order, then file order
}

var shardName = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})\.gguf$`)

// OpenSet opens the model path belongs to: path alone when its name is not a
// shard's, every shard of the split otherwise (path may name any of them). It
// refuses a split with a shard missing, a shard that says it is another, a
// tensor in two shards, or a tensor count that is not the one the split
// declares: a model short of a shard would otherwise load short of its layers.
func OpenSet(path string) (*Set, error) {
	paths := []string{path}
	if m := shardName.FindStringSubmatch(path); m != nil {
		n, _ := strconv.Atoi(m[3])
		if n < 1 {
			return nil, fmt.Errorf("%s: a split of %d files", path, n)
		}
		paths = paths[:0]
		for i := 1; i <= n; i++ {
			paths = append(paths, fmt.Sprintf("%s-%05d-of-%s.gguf", m[1], i, m[3]))
		}
	}
	s := &Set{where: map[string]*File{}}
	for i, p := range paths {
		f, err := Open(p)
		if err != nil {
			s.Close()
			return nil, err
		}
		s.files = append(s.files, f)
		if len(paths) > 1 {
			no, okNo := metaInt(f.meta["split.no"])
			count, okCount := metaInt(f.meta["split.count"])
			if !okNo || !okCount || no != int64(i) || count != int64(len(paths)) {
				s.Close()
				return nil, fmt.Errorf("%s: its metadata says shard %v of %v, its name %d of %d",
					p, f.meta["split.no"], f.meta["split.count"], i+1, len(paths))
			}
		}
		for _, name := range f.tensorText {
			if _, dup := s.where[name]; dup {
				s.Close()
				return nil, fmt.Errorf("%s: tensor %q is in an earlier shard too", p, name)
			}
			s.where[name] = f
			s.names = append(s.names, name)
		}
	}
	if want, ok := metaInt(s.files[0].meta["split.tensors.count"]); ok && want != int64(len(s.names)) {
		s.Close()
		return nil, fmt.Errorf("%s: the split declares %d tensors, its shards hold %d", paths[0], want, len(s.names))
	}
	return s, nil
}

// metaInt is a metadata value as an integer, whichever integer kind stored it.
func metaInt(v any) (int64, bool) {
	switch x := v.(type) {
	case uint64:
		return int64(x), true
	case int64:
		return x, true
	}
	return 0, false
}

// Metadata is the first shard's: the model's. The other shards repeat only
// what names them.
func (s *Set) Metadata() map[string]any { return s.files[0].meta }

// Names returns the tensor names sorted; TensorNames in shard then file order.
func (s *Set) Names() []string {
	names := append([]string(nil), s.names...)
	sort.Strings(names)
	return names
}

func (s *Set) TensorNames() []string { return append([]string(nil), s.names...) }

func (s *Set) Has(name string) bool { return s.where[name] != nil }

func (s *Set) file(name string) (*File, error) {
	if f := s.where[name]; f != nil {
		return f, nil
	}
	return nil, fmt.Errorf("tensor %q not found", name)
}

func (s *Set) Info(name string) (typeName string, t TensorType, shape []int, err error) {
	f, err := s.file(name)
	if err != nil {
		return "", 0, nil, err
	}
	return f.Info(name)
}

func (s *Set) Size(name string) (int64, error) {
	f, err := s.file(name)
	if err != nil {
		return 0, err
	}
	return f.Size(name)
}

func (s *Set) Raw(name string) (t TensorType, shape []int, raw []byte, err error) {
	f, err := s.file(name)
	if err != nil {
		return 0, nil, nil, err
	}
	return f.Raw(name)
}

func (s *Set) F32(name string) ([]float32, []int, error) {
	f, err := s.file(name)
	if err != nil {
		return nil, nil, err
	}
	return f.F32(name)
}

func (s *Set) Rows(name string, rows []int) ([]float32, int, error) {
	f, err := s.file(name)
	if err != nil {
		return nil, 0, err
	}
	return f.Rows(name, rows)
}

// Close releases every shard's handle.
func (s *Set) Close() error {
	var first error
	for _, f := range s.files {
		if err := f.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}
