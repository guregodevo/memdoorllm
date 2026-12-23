package qwen

import "math"

// ScaledRopeFreqs is the per-dim frequencies of the config's RoPE
// scaling over dims rotated dimensions (theta_i = pos/freqs[i], as
// RoPEFreqs reads them), nil for plain RoPE: Llama 3's smooth scaling of
// the long wavelengths (mlx-lm Llama3RoPE), or a linear one (every
// position divided by the factor).
func ScaledRopeFreqs(cfg Config, dims int) []float32 {
	switch cfg.RopeScaling {
	case "llama3":
		return llama3Freqs(dims, cfg.RopeBase, cfg.RopeFactor, cfg.RopeLowFreq, cfg.RopeHighFreq, cfg.RopeOrigMaxPos)
	case "linear":
		out := make([]float32, dims/2)
		for i := range out {
			out[i] = float32(math.Pow(float64(cfg.RopeBase), float64(2*i)/float64(dims)) * float64(cfg.RopeFactor))
		}
		return out
	}
	return nil
}

// llama3Freqs computes the rope-scaled per-dim frequencies (mlx-lm Llama3RoPE).
func llama3Freqs(headDim int, base, factor, lowF, highF float32, origCtx int) []float32 {
	half := headDim / 2
	out := make([]float32, half)
	lowWavelen := float64(origCtx) / float64(lowF)
	highWavelen := float64(origCtx) / float64(highF)
	for i := 0; i < half; i++ {
		freq := math.Pow(float64(base), float64(2*i)/float64(headDim))
		wavelen := 2 * math.Pi * freq
		f := freq
		if wavelen > lowWavelen {
			f = freq * float64(factor)
		}
		if wavelen > highWavelen && wavelen < lowWavelen {
			sf := (float64(origCtx)/wavelen - float64(lowF)) / (float64(highF) - float64(lowF))
			f = f / ((1-sf)/float64(factor) + sf)
		}
		out[i] = float32(f)
	}
	return out
}
