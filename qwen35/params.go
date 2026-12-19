package qwen35

import (
	"slices"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/qwen"
)

// Params lists the weights an edit may replace, by checkpoint name. The
// embedding is not one (its table is read by row, not multiplied), nor is
// A_log: the model keeps -exp(A_log), folded at load.
//
// Projections loaded as one layer (MEMDOORLLM_FUSE_PROJ=1) are not listed:
// an edit loads the model without it.
func (m *Model) Params() []qwen.Param {
	var ps []qwen.Param
	root := m.Desc.Prefix
	for i, bl := range m.Blocks {
		l := m.Desc.Layers[i]
		if bl.InputNorm != nil {
			ps = append(ps, qwen.NormParam(root+l.InputNorm.Path, bl.InputNorm))
		}
		if bl.PostNorm != nil {
			ps = append(ps, qwen.NormParam(root+l.PostNorm.Path, bl.PostNorm))
		}
		if bl.FFN != nil {
			ps = append(ps,
				qwen.QuantParam(root+l.FFN.Path+".gate_proj", bl.FFN.Gate),
				qwen.QuantParam(root+l.FFN.Path+".up_proj", bl.FFN.Up),
				qwen.QuantParam(root+l.FFN.Path+".down_proj", bl.FFN.Down),
			)
		}
		if e := bl.Experts; e != nil {
			ps = append(ps, qwen.QuantParam(root+l.FFN.Path+".gate", e.Router))
		}
		if l.FFN.Kind == blocks.FusedMLP { // the checkpoint's own gate_up_proj
			ps = append(ps, qwen.QuantParam(root+l.FFN.Path+".gate_up_proj", bl.FFN.GateUp))
		}
		if d := bl.Linear; d != nil {
			la := root + l.Mixer.Path
			ps = append(ps,
				qwen.QuantParam(la+".in_proj_qkv", d.InQKV),
				qwen.QuantParam(la+".in_proj_z", d.InZ),
				qwen.QuantParam(la+".in_proj_a", d.InA),
				qwen.QuantParam(la+".in_proj_b", d.InB),
				qwen.QuantParam(la+".out_proj", d.OutProj),
				qwen.Param{Name: la + ".conv1d.weight", Plain: &d.ConvW},
				qwen.Param{Name: la + ".dt_bias", Plain: &d.DtBias, Refold: d.refold},
				qwen.Param{Name: la + ".norm.weight", Plain: &d.NormW, Refold: d.refold},
			)
		}
		if mb := bl.Mamba; mb != nil {
			mp := root + l.Mixer.Path
			ps = append(ps,
				qwen.QuantParam(mp+".in_proj", mb.InProj),
				qwen.QuantParam(mp+".out_proj", mb.OutProj),
				qwen.Param{Name: mp + ".conv1d.weight", Plain: &mb.ConvW},
				qwen.Param{Name: mp + ".norm.weight", Plain: &mb.NormW},
			)
		}
		if c := bl.Conv; c != nil {
			sc := root + l.Mixer.Path
			ps = append(ps,
				qwen.QuantParam(sc+".in_proj", c.InProj),
				qwen.QuantParam(sc+".out_proj", c.OutProj),
				qwen.Param{Name: sc + ".conv.weight", Plain: &c.ConvW},
			)
		}
		if a := bl.Attn; a != nil {
			sa := root + l.Mixer.Path
			ps = append(ps,
				qwen.QuantParam(sa+".q_proj", a.QProj),
				qwen.QuantParam(sa+".k_proj", a.KProj),
				qwen.QuantParam(sa+".v_proj", a.VProj),
				qwen.QuantParam(sa+".o_proj", a.OProj),
			)
			if l.Mixer.Kind == blocks.FusedAttention { // the checkpoint's own qkv_proj
				ps = append(ps, qwen.QuantParam(sa+".qkv_proj", a.QKV))
			}
			if a.QNorm != nil {
				ps = append(ps, qwen.NormParam(sa+".q_norm", a.QNorm), qwen.NormParam(sa+".k_norm", a.KNorm))
			}
		}
	}
	if m.Norm != nil { // none on streams: their mixer is in its place
		ps = append(ps, qwen.NormParam(root+m.Desc.Norm.Path, m.Norm))
	}
	if m.LMHead != nil {
		ps = append(ps, qwen.QuantParam(root+m.Desc.Head.Path, m.LMHead))
	}
	return slices.DeleteFunc(ps, func(p qwen.Param) bool { return p.Quant == nil && p.Plain == nil })
}
