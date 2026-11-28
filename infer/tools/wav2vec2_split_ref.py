"""Pinned emulation of spirivia-infer's wav2vec2 split precision plan (w2v2-f32split-v1), for T1.

Same environment and rules as wav2vec2_ref.py (whose functions it imports: the reference forward, the
model load with its weight check, whisperx's slicing). Every GEMM-shaped op (the extractor convs, the
projections, the positional conv, the lm head) is computed as the device does it:
  y = Ah Wh^T + (Ah Wl^T + Al Wh^T) * 2^-11 + bias,
  Xh = f16(X), Xl = f16((X - Xh) * 2^11), for A (activations) and W (weights);
everything else (LayerNorm, GELU, attention, softmax) in fp32. Both generator CRCs go into the file.

  golden <wav> <asr.pkl> <out_dir> <tag> <seg> <t0> <t1>   -> golden_split_<tag>.safetensors (emus.<tap>)
"""
import json, os, sys, zlib

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wav2vec2_ref as R  # noqa: E402


def crc():
    with open(os.path.abspath(__file__), "rb") as f:
        return zlib.crc32(f.read()) & 0xFFFFFFFF


def split(x):
    h = x.half().float()
    return h, ((x - h) * 2048.0).half().float()


def lin(x, w, b):
    xh, xl = split(x)
    wh, wl = split(w)
    y = F.linear(xh, wh) + (F.linear(xh, wl) + F.linear(xl, wh)) * (1.0 / 2048.0)
    return y if b is None else y + b


def conv(x, w, b, **kw):
    xh, xl = split(x)
    wh, wl = split(w)
    y = F.conv1d(xh, wh, None, **kw) + (F.conv1d(xh, wl, None, **kw) + F.conv1d(xl, wh, None, **kw)) * (1.0 / 2048.0)
    return y if b is None else y + b[None, :, None]


def emulate(model, wave):
    w2 = model.wav2vec2
    taps = {}
    x = wave[None]
    for l, layer in enumerate(w2.feature_extractor.conv_layers):
        c = conv(x, layer.conv.weight, layer.conv.bias, stride=layer.conv.stride)
        c = F.layer_norm(c.transpose(1, 2), (c.shape[1],), layer.layer_norm.weight, layer.layer_norm.bias, layer.layer_norm.eps)
        g = F.gelu(c)
        taps[f"conv{l}"] = g[0]
        x = g.transpose(1, 2)
    ext = x.transpose(1, 2)
    fp = w2.feature_projection
    y = F.layer_norm(ext, (512,), fp.layer_norm.weight, fp.layer_norm.bias, fp.layer_norm.eps)
    h = lin(y, fp.projection.weight, fp.projection.bias)
    taps["proj"] = h[0]
    enc = w2.encoder
    pc = enc.pos_conv_embed.conv
    p = conv(h.transpose(1, 2), pc.weight, pc.bias, padding=pc.padding, groups=pc.groups)[:, :, :-1]
    h = h + F.gelu(p).transpose(1, 2)
    taps["pos"] = h[0]
    for i, L in enumerate(enc.layers):
        a = L.attention
        xa = L.layer_norm(h)
        q, k, v = (lin(xa, m.weight, m.bias) for m in (a.q_proj, a.k_proj, a.v_proj))
        T = h.shape[1]
        sh = lambda t: t.view(1, T, 16, 64).transpose(1, 2)
        att = torch.softmax((sh(q) * a.scaling) @ sh(k).transpose(-1, -2), dim=-1) @ sh(v)
        h = h + lin(att.transpose(1, 2).reshape(1, T, 1024), a.out_proj.weight, a.out_proj.bias)
        ff = L.feed_forward
        xf = L.final_layer_norm(h)
        h = h + lin(F.gelu(lin(xf, ff.intermediate_dense.weight, ff.intermediate_dense.bias)), ff.output_dense.weight, ff.output_dense.bias)
        taps[f"layer{i}"] = h[0]
    fin = enc.layer_norm(h)
    taps["final"] = fin[0]
    logits = lin(fin, model.lm_head.weight, model.lm_head.bias)
    taps["logits"] = logits[0]
    taps["emissions"] = torch.log_softmax(logits, dim=-1)[0]
    return taps


def golden(wav, asr_pkl, out_dir, tag, seg, t0, t1):
    R.setup(1)
    model, meta, nw = R.load_model()
    audio = R.load_audio(wav)
    s = R.segments(asr_pkl)[seg]
    a, b = (s["start"], s["end"]) if t1 <= t0 else (s["start"] + t0, s["start"] + t1)
    wave = R.seg_wave(audio, a, b)
    from safetensors.torch import save_file
    with torch.inference_mode():
        ref = R.reference(model, wave)
        emu = emulate(model, wave)
    out = {f"emus.{k}": emu[k].contiguous().float() for k in ref}
    md = R.provenance(1)
    md.update({"split_generator_crc32": crc(), "tag": tag, "segment": seg, "t0": a, "t1": b, "samples": int(wave.shape[-1]), "weights_checked": nw,
               "emus_vs_ref_max": {k: float((emu[k] - ref[k]).abs().max()) for k in ref}})
    save_file(out, os.path.join(out_dir, f"golden_split_{tag}.safetensors"), metadata={"meta": json.dumps(md)})
    print(json.dumps({"tag": tag, "emus_vs_ref_emissions_max": md["emus_vs_ref_max"]["emissions"]}))


if __name__ == "__main__":
    if sys.argv[1] == "golden":
        golden(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8]))
    else:
        raise SystemExit(__doc__)
