// Package safetensors is a minimal lazy reader for the .safetensors format:
// an 8-byte little-endian header length, a JSON header mapping tensor name ->
// {dtype, shape, data_offsets}, then the raw tensor bytes. Tensors are read on
// demand by byte range so we never load the whole multi-GB file.
//
// It also reads SHARDED models — the convention Hugging Face uses for large
// checkpoints: a model.safetensors.index.json whose "weight_map" names which
// model-XXXXX-of-XXXXX.safetensors file holds each tensor. Each shard is itself
// a normal safetensors file with its own header, so routing is by shard: open
// every shard once, merge their headers, and remember which shard each tensor
// lives in. Get/Close behave identically for single-file and sharded models.
package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"sync/atomic"
)

type entry struct {
	Dtype       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
	shard       int      // index into File.shards holding this tensor's bytes

	// How it is read, where not as its bytes are (views.go): made of rows
	// of others (Join), plus a constant (AddOne), its values of bits each
	// widened to 8 (Widen; Shape is the widened one's).
	parts []part
	plus  float32
	bits  int
}

// shard is one backing .safetensors file: its handle plus the byte offset where
// the tensor data section begins (after the 8-byte length + JSON header).
type shard struct {
	f         *os.File
	dataStart int64
}

// File is an open safetensors model (one or more shards) with a parsed,
// merged index.
type File struct {
	shards   []shard
	index    map[string]entry
	metadata map[string]string

	mapMu sync.Mutex
	// closing is set by Close, which then waits for warming: the reads of
	// mapped rows under way (MappedRows.Warm).
	closing atomic.Bool
	warming sync.WaitGroup
	maps    map[mapKey]mapped // Map's mappings, by where the tensor lies

	// stacks are tensors made of others of one shape, one a row (Stack),
	// by name; parts are the tensors they hold, no longer listed.
	stacks map[string][]string
	parts  map[string]bool

	// fp8Block is the side of a block of fp8 weights one f32
	// weight_scale_inv covers (SetFP8Block); 0 when the checkpoint holds
	// none.
	fp8Block int
}

// FP8BlockSize is the side of an fp8 weight block one .weight_scale_inv
// covers, 0 when the checkpoint is not fp8 with block scales.
func (s *File) FP8BlockSize() int { return s.fp8Block }

// SetFP8Block sets the side of an fp8 weight block one weight_scale_inv
// covers: quantization_config.weight_block_size.
func (s *File) SetFP8Block(n int) { s.fp8Block = n }

// Stack lists a tensor name made of parts, tensors of one dtype and shape
// stacked one a row: [len(parts), ...]. Its parts are no longer listed by
// Names. Get, Info and StackedRow read it; Map does not. A stack whose
// parts the file does not hold is left out.
func (s *File) Stack(stacks map[string][]string) {
	for name, parts := range stacks {
		if len(parts) == 0 {
			continue
		}
		if _, ok := s.index[parts[0]]; !ok {
			continue
		}
		if s.stacks == nil {
			s.stacks, s.parts = map[string][]string{}, map[string]bool{}
		}
		s.stacks[name] = parts
		for _, p := range parts {
			s.parts[p] = true
		}
	}
}

// mapped is a tensor's bytes within the mapping of the pages that hold it.
type mapped struct{ region, data []byte }

// mapKey is a tensor's place: its shard and its first byte there.
type mapKey struct {
	shard int
	at    int64
}

// Metadata returns the __metadata__ string map merged across shards (nil when
// none was present).
func (s *File) Metadata() map[string]string { return s.metadata }

// Rename gives tensors other names: names maps a tensor's name in the
// checkpoint to the one it is read by. A name the file does not hold is
// left out, so renaming twice is renaming once.
func (s *File) Rename(names map[string]string) {
	moved := map[string]entry{}
	for from, to := range names {
		if e, ok := s.index[from]; ok && from != to {
			moved[to] = e
			delete(s.index, from)
		}
	}
	for to, e := range moved {
		s.index[to] = e
	}
}

// Names returns the indexed tensor names in sorted order.
func (s *File) Names() []string {
	names := make([]string, 0, len(s.index))
	for n := range s.index {
		if !s.parts[n] {
			names = append(names, n)
		}
	}
	for n := range s.stacks {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// Open parses a single .safetensors file's header and indexes its tensors
// without reading their data.
func Open(path string) (*File, error) {
	f := &File{index: map[string]entry{}}
	if err := f.addShard(path); err != nil {
		return nil, err
	}
	return f, nil
}

// OpenModel opens a model directory, transparently handling both a single
// model.safetensors and a sharded model (model.safetensors.index.json +
// model-XXXXX-of-XXXXX.safetensors). Callers use the same Get/Close API either
// way — this is the entry point model loaders should prefer over Open so large
// (sharded) checkpoints just work.
func OpenModel(dir string) (*File, error) {
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idxPath); err == nil {
		return openSharded(dir, idxPath)
	}
	return Open(filepath.Join(dir, "model.safetensors"))
}

// openSharded reads the index's weight_map to learn the set of shard files,
// then opens and merges each. The per-shard header (not the weight_map) is the
// authority on tensor offsets, so the map is used only to enumerate files.
func openSharded(dir, idxPath string) (*File, error) {
	raw, err := os.ReadFile(idxPath)
	if err != nil {
		return nil, err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, fmt.Errorf("parse %s: %w", filepath.Base(idxPath), err)
	}
	if len(idx.WeightMap) == 0 {
		return nil, fmt.Errorf("%s: empty weight_map", filepath.Base(idxPath))
	}
	names := uniqueShardFiles(idx.WeightMap)
	for _, name := range names {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			// An index left from another conversion of the model (one
			// Qwen3-VL 4-bit names the four shards of its bf16 original
			// beside two of its own): the shards in the directory, whose
			// headers say what each holds, are the checkpoint.
			present, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
			if len(present) == 0 {
				return nil, fmt.Errorf("%s names %s, absent, and the directory has no .safetensors", filepath.Base(idxPath), name)
			}
			names = names[:0]
			for _, p := range present {
				names = append(names, filepath.Base(p))
			}
			sort.Strings(names)
			break
		}
	}
	f := &File{index: map[string]entry{}}
	for _, name := range names {
		if err := f.addShard(filepath.Join(dir, name)); err != nil {
			f.Close()
			return nil, err
		}
	}
	return f, nil
}

// uniqueShardFiles returns the distinct shard filenames in deterministic order.
func uniqueShardFiles(weightMap map[string]string) []string {
	seen := map[string]bool{}
	var files []string
	for _, file := range weightMap {
		if !seen[file] {
			seen[file] = true
			files = append(files, file)
		}
	}
	sort.Strings(files)
	return files
}

// addShard opens one .safetensors file, parses its header, and merges its
// tensors into the index tagged with this shard's position.
func (f *File) addShard(path string) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	var hdrLen uint64
	if err := binary.Read(file, binary.LittleEndian, &hdrLen); err != nil {
		file.Close()
		return fmt.Errorf("read header length: %w", err)
	}
	hdr := make([]byte, hdrLen)
	if _, err := file.ReadAt(hdr, 8); err != nil {
		file.Close()
		return fmt.Errorf("read header: %w", err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hdr, &raw); err != nil {
		file.Close()
		return fmt.Errorf("parse header: %w", err)
	}
	si := len(f.shards)
	for name, msg := range raw {
		if name == "__metadata__" {
			// Retain the string map so callers can read invalidation headers
			// (e.g. the KV-snapshot's model identity). Values that aren't
			// plain strings are ignored, matching the safetensors spec.
			if f.metadata == nil {
				f.metadata = map[string]string{}
			}
			var md map[string]string
			if json.Unmarshal(msg, &md) == nil {
				for k, v := range md {
					f.metadata[k] = v
				}
			}
			continue
		}
		var e entry
		if err := json.Unmarshal(msg, &e); err != nil {
			file.Close()
			return fmt.Errorf("parse entry %q: %w", name, err)
		}
		if _, dup := f.index[name]; dup {
			file.Close()
			return fmt.Errorf("duplicate tensor %q across shards", name)
		}
		e.shard = si
		f.index[name] = e
	}
	f.shards = append(f.shards, shard{f: file, dataStart: int64(8 + hdrLen)})
	return nil
}

// Get returns the dtype, shape, and raw bytes of a named tensor, read on demand
// from whichever shard holds it.
func (s *File) Get(name string) (dtype string, shape []int, raw []byte, err error) {
	if parts, ok := s.stacks[name]; ok {
		for i, p := range parts {
			d, sh, r, err := s.Get(p)
			if err != nil {
				return "", nil, nil, err
			}
			if i == 0 {
				dtype, shape = d, append([]int{len(parts)}, sh...)
				raw = make([]byte, 0, len(r)*len(parts))
			} else if d != dtype || !equalInts(sh, shape[1:]) {
				return "", nil, nil, fmt.Errorf("stack %q: %s %v beside %s %v", name, d, sh, dtype, shape[1:])
			}
			raw = append(raw, r...)
		}
		return dtype, shape, raw, nil
	}
	e, ok := s.index[name]
	if !ok {
		return "", nil, nil, fmt.Errorf("tensor %q not found", name)
	}
	buf, err := s.read(e)
	if err != nil {
		return "", nil, nil, fmt.Errorf("read tensor %q: %w", name, err)
	}
	return e.Dtype, e.Shape, buf, nil
}

// dtypeSize returns the byte width of a safetensors dtype.
func dtypeSize(dt string) int {
	switch dt {
	case "F32", "I32", "U32":
		return 4
	case "F16", "BF16", "I16", "U16":
		return 2
	case "I8", "U8", "F8_E4M3", "F8_E5M2":
		return 1
	case "F64", "I64", "U64":
		return 8
	}
	return 0
}

// StackedRow reads a single row (e.g. one MoE expert) out of a stacked tensor
// [nrows, ...] WITHOUT materializing the whole stack — it seeks to that row's
// contiguous byte range and reads only it. This is the primitive that lets the
// expert-offload engine touch ~8 of 128 experts per token instead of all of
// them. Returns the row's dtype, its shape (the stacked shape minus the leading
// axis), and the raw bytes.
func (s *File) StackedRow(name string, row int) (dtype string, rowShape []int, raw []byte, err error) {
	if parts, ok := s.stacks[name]; ok {
		if row < 0 || row >= len(parts) {
			return "", nil, nil, fmt.Errorf("row %d out of range [0,%d) for %q", row, len(parts), name)
		}
		return s.Get(parts[row])
	}
	e, ok := s.index[name]
	if !ok {
		return "", nil, nil, fmt.Errorf("tensor %q not found", name)
	}
	if len(e.Shape) < 2 {
		return "", nil, nil, fmt.Errorf("tensor %q is not stacked (shape %v)", name, e.Shape)
	}
	if row < 0 || row >= e.Shape[0] {
		return "", nil, nil, fmt.Errorf("row %d out of range [0,%d) for %q", row, e.Shape[0], name)
	}
	if dtypeSize(e.Dtype) == 0 {
		return "", nil, nil, fmt.Errorf("unsupported dtype %q for %q", e.Dtype, name)
	}
	buf := make([]byte, e.rowBytes())
	if err := s.readRow(e, row, buf); err != nil {
		return "", nil, nil, fmt.Errorf("read row %d of %q: %w", row, name, err)
	}
	if buf, err = e.as(buf); err != nil {
		return "", nil, nil, fmt.Errorf("read row %d of %q: %w", row, name, err)
	}
	return e.Dtype, append([]int(nil), e.Shape[1:]...), buf, nil
}

// Close releases every backing shard, returning the first close error.
// Size is the bytes tensor name takes in its file, 0 when the checkpoint
// has none of that name: what a plan made from the headers counts
// (llm.Explain), with nothing read.
func (s *File) Size(name string) int64 {
	e, ok := s.index[name]
	if !ok {
		return 0
	}
	return e.size()
}

func (s *File) Close() error {
	var firstErr error
	s.mapMu.Lock()
	s.closing.Store(true)
	s.mapMu.Unlock()
	s.warming.Wait()
	s.mapMu.Lock()
	for name, m := range s.maps {
		if err := unmapRegion(m.region); err != nil && firstErr == nil {
			firstErr = err
		}
		delete(s.maps, name)
	}
	s.mapMu.Unlock()
	for _, sh := range s.shards {
		if sh.f == nil {
			continue
		}
		if err := sh.f.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// Info returns a tensor's dtype and shape from the header, reading no data.
func (s *File) Info(name string) (dtype string, shape []int, err error) {
	if parts, ok := s.stacks[name]; ok {
		d, sh, err := s.Info(parts[0])
		if err != nil {
			return "", nil, err
		}
		return d, append([]int{len(parts)}, sh...), nil
	}
	e, ok := s.index[name]
	if !ok {
		return "", nil, fmt.Errorf("tensor %q not found", name)
	}
	return e.Dtype, append([]int(nil), e.Shape...), nil
}

// Map returns a tensor's bytes as a read-only mapping of its file: a row
// read from it is a copy out of the page cache, where ReadStackedRow is a
// system call a row. Qwen4-35B-A3B reads 16 n-gram tables' rows for every
// token, three tensors each: 52,800 pread calls a prompt of 1,100 tokens,
// 5.5 s of the host's 13.2 s while 40 prompts were read (RTX 5090 host,
// pprof). The mapping lasts until Close; the pages a caller never reads
// are never loaded. An error where files cannot be mapped: read rows then.
func (s *File) Map(name string) ([]byte, error) {
	e, ok := s.index[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not found", name)
	}
	if e.parts != nil || e.plus != 0 || e.bits != 0 {
		return nil, fmt.Errorf("%s: its bytes are not in the file as they are read", name)
	}
	data, err := s.mapEntry(e)
	if err != nil {
		return nil, fmt.Errorf("map %q: %w", name, err)
	}
	return data, nil
}

// mapEntry is the bytes of an entry of the file, mapped once.
func (s *File) mapEntry(e entry) ([]byte, error) {
	s.mapMu.Lock()
	defer s.mapMu.Unlock()
	key := mapKey{e.shard, e.DataOffsets[0]}
	if m, ok := s.maps[key]; ok {
		return m.data, nil
	}
	sh := s.shards[e.shard]
	off, n := sh.dataStart+e.DataOffsets[0], e.DataOffsets[1]-e.DataOffsets[0]
	page := int64(os.Getpagesize())
	lead := off % page
	region, err := mapRegion(sh.f, off-lead, int(lead+n))
	if err != nil {
		return nil, err
	}
	if s.maps == nil {
		s.maps = map[mapKey]mapped{}
	}
	m := mapped{region: region, data: region[lead : lead+n : lead+n]}
	s.maps[key] = m
	return m.data, nil
}

// ReadStackedRow reads row of a stacked tensor [nrows, ...] into dst, which
// must be exactly one row long: StackedRow for a caller that keeps its own
// buffer. Safe to call from several goroutines.
func (s *File) ReadStackedRow(name string, row int, dst []byte) error {
	e, ok := s.index[name]
	if !ok {
		return fmt.Errorf("tensor %q not found", name)
	}
	if len(e.Shape) < 2 || row < 0 || row >= e.Shape[0] {
		return fmt.Errorf("row %d is not in %q (shape %v)", row, name, e.Shape)
	}
	if e.plus != 0 || e.bits != 0 {
		return fmt.Errorf("%s: its rows are not in the file as they are read", name)
	}
	if rowBytes := e.rowBytes(); int64(len(dst)) != rowBytes {
		return fmt.Errorf("a row of %q is %d bytes, the buffer is %d", name, rowBytes, len(dst))
	}
	if err := s.readRow(e, row, dst); err != nil {
		return fmt.Errorf("read row %d of %q: %w", row, name, err)
	}
	return nil
}

// readRow is the file's bytes of a row of e.
func (s *File) readRow(e entry, row int, dst []byte) error {
	e, row = e.at(row)
	sh := s.shards[e.shard]
	_, err := sh.f.ReadAt(dst, sh.dataStart+e.DataOffsets[0]+int64(row)*int64(len(dst)))
	return err
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
