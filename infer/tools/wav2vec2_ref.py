"""Pinned reference generator for spirivia-infer's wav2vec2 (T1 goldens, T3 canary, trellis bit-equality).

Run with the lab venv (torch 2.8.0+cpu, transformers 4.57.6, whisperx 3.7.4), offline, one thread unless
--threads says otherwise. Deterministic algorithms on. The generator's CRC32 goes into every file it
writes; the Rust tests refuse a fixture whose CRC differs from this file's (a stale fixture).

  golden <wav> <asr.pkl> <out_dir> <tag> <seg> <t0> <t1>
      one window (seconds [t0, t1) inside ASR segment <seg>, or the whole segment when t1 <= t0):
      per-layer activations of the production model (HF Wav2Vec2ForCTC as whisperx loads it), and of
      an emulation of spirivia-infer's precision plan (f16 weights; f16 storage where the GPU program
      stores f16; f32 elsewhere), plus the max |x| at every f16 storage point.
  align <wav> <asr.pkl> <out_dir> <tag>
      whisperx.align exactly as the lab calls it (pt, cpu, no char alignments, inside the lab's
      trimmed_char_tails: `trimmed_char_tails` below is a copy of spirivia-lab liblab/asr.py's), with each segment's
      emissions (log_softmax of the model's logits, as whisperx computes them), the punkt sentence spans
      it used, and its output, floats as IEEE bit patterns.

Model: jonatasgrosman/wav2vec2-large-xlsr-53-portuguese (whisperx DEFAULT_ALIGN_MODELS_HF["pt"]),
resolved by transformers from the HF cache (refs/main = 634ac655299bcdc46c83bc01da9bab52d2987e4f). The
generator checks that the loaded state dict equals the safetensors file spirivia-infer packs, bit for bit.
"""
import json, os, pickle, struct, sys, zlib

import numpy as np
import torch
import torch.nn.functional as F

SNAP_ST = os.path.expanduser("~/.cache/huggingface/hub/models--jonatasgrosman--wav2vec2-large-xlsr-53-portuguese/snapshots/66153c537449086b14c100226b65a7cfa32b9bd0/model.safetensors")
MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese"
SR = 16000


def gen_crc():
    with open(os.path.abspath(__file__), "rb") as f:
        return zlib.crc32(f.read()) & 0xFFFFFFFF


def bits(x):
    return None if x is None else "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def provenance(threads):
    import transformers, whisperx  # noqa
    from importlib.metadata import version
    return {
        "generator_crc32": gen_crc(), "torch": torch.__version__, "transformers": transformers.__version__,
        "whisperx": version("whisperx"), "numpy": np.__version__, "model": MODEL, "threads": threads,
        "deterministic": True, "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }


def setup(threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)


def load_model():
    import whisperx
    model, meta = whisperx.load_align_model(language_code="pt", device="cpu")
    model.eval()
    from safetensors.torch import load_file
    st = load_file(SNAP_ST)
    sd = model.state_dict()
    # weight norm: transformers keeps (g, v) as parametrizations; compare those
    n = 0
    for k, v in st.items():
        k2 = k
        if k2 not in sd:
            k2 = k.replace("conv.weight_g", "conv.parametrizations.weight.original0").replace("conv.weight_v", "conv.parametrizations.weight.original1")
        if k2 not in sd:
            if k == "wav2vec2.masked_spec_embed":
                continue
            raise SystemExit(f"safetensors key {k} not in the loaded model")
        if not torch.equal(sd[k2], v):
            raise SystemExit(f"loaded weight {k2} differs from {SNAP_ST}")
        n += 1
    return model, meta, n


def segments(asr_pkl):
    with open(asr_pkl, "rb") as f:
        a = pickle.load(f)
    return a["segments"]


def load_audio(wav):
    import whisperx
    return whisperx.load_audio(wav)


def seg_wave(audio, t1, t2):
    """Exactly whisperx.align's slicing and short-segment pad."""
    f1, f2 = int(t1 * SR), int(t2 * SR)
    w = torch.from_numpy(audio)[None, :][:, f1:f2]
    if w.shape[-1] < 400:
        w = F.pad(w, (0, 400 - w.shape[-1]))
    return w


# ------------------------------------------------------------------------------------------- golden

def emulate(model, wave, r16):
    """spirivia-infer's program as torch ops. r16: round to f16 where the GPU stores f16."""
    R = (lambda x: x.half().float()) if r16 else (lambda x: x)
    w2 = model.wav2vec2
    taps, maxabs = {}, {}

    def store16(name, x):
        maxabs[name] = max(maxabs.get(name, 0.0), float(x.abs().max()))
        return R(x)

    x = wave[None]  # [1, 1, L]
    for l, layer in enumerate(w2.feature_extractor.conv_layers):
        c = F.conv1d(x, R(layer.conv.weight), layer.conv.bias, stride=layer.conv.stride)
        c = F.layer_norm(c.transpose(1, 2), (c.shape[1],), layer.layer_norm.weight, layer.layer_norm.bias, layer.layer_norm.eps)
        g = store16("conv_gelu", F.gelu(c))  # [1, T, 512]
        taps[f"conv{l}"] = g[0]
        x = g.transpose(1, 2)
    ext = x.transpose(1, 2)  # [1, T, 512]
    fp = w2.feature_projection
    y = store16("ln", F.layer_norm(ext, (512,), fp.layer_norm.weight, fp.layer_norm.bias, fp.layer_norm.eps))
    h = F.linear(y, R(fp.projection.weight), fp.projection.bias)
    taps["proj"] = h[0]
    enc = w2.encoder
    pc = enc.pos_conv_embed.conv
    hin = store16("pos_in", h).transpose(1, 2)
    p = F.conv1d(hin, R(pc.weight), pc.bias, padding=pc.padding, groups=pc.groups)[:, :, :-1]
    h = h + F.gelu(p).transpose(1, 2)
    taps["pos"] = h[0]
    for i, L in enumerate(enc.layers):
        a = L.attention
        xa = store16("ln", L.layer_norm(h))
        q = store16("qkv", F.linear(xa, R(a.q_proj.weight), a.q_proj.bias))
        k = store16("qkv", F.linear(xa, R(a.k_proj.weight), a.k_proj.bias))
        v = store16("qkv", F.linear(xa, R(a.v_proj.weight), a.v_proj.bias))
        T = h.shape[1]
        sh = lambda t: t.view(1, T, 16, 64).transpose(1, 2)
        att = torch.softmax((sh(q) * a.scaling) @ sh(k).transpose(-1, -2), dim=-1) @ sh(v)
        o = store16("attn", att.transpose(1, 2).reshape(1, T, 1024))
        h = h + F.linear(o, R(a.out_proj.weight), a.out_proj.bias)
        ff = L.feed_forward
        xf = store16("ln", L.final_layer_norm(h))
        f1 = store16("fc1", F.gelu(F.linear(xf, R(ff.intermediate_dense.weight), ff.intermediate_dense.bias)))
        h = h + F.linear(f1, R(ff.output_dense.weight), ff.output_dense.bias)
        taps[f"layer{i}"] = h[0]
    fin = store16("ln", enc.layer_norm(h))
    taps["final"] = fin[0]
    logits = F.linear(fin, R(model.lm_head.weight), model.lm_head.bias)
    taps["logits"] = logits[0]
    taps["emissions"] = torch.log_softmax(logits, dim=-1)[0]
    return taps, maxabs


def reference(model, wave):
    """The production forward (HF), taps through hooks and hidden states."""
    taps, hooks = {}, []
    w2 = model.wav2vec2
    for l, layer in enumerate(w2.feature_extractor.conv_layers):
        hooks.append(layer.register_forward_hook(lambda m, i, o, l=l: taps.__setitem__(f"conv{l}", o[0].transpose(0, 1).clone())))
    hooks.append(w2.feature_projection.register_forward_hook(lambda m, i, o: taps.__setitem__("proj", o[0][0].clone())))
    hooks.append(w2.encoder.layers[-1].register_forward_hook(lambda m, i, o: taps.__setitem__("layer23", o[0][0].clone())))
    out = model(wave, output_hidden_states=True)
    for h in hooks:
        h.remove()
    hs = out.hidden_states
    taps["pos"] = hs[0][0]
    for i in range(23):
        taps[f"layer{i}"] = hs[i + 1][0]
    taps["final"] = hs[24][0]
    taps["logits"] = out.logits[0]
    taps["emissions"] = torch.log_softmax(out.logits, dim=-1)[0]
    return taps


def golden(wav, asr_pkl, out_dir, tag, seg, t0, t1):
    setup(1)
    model, meta, nw = load_model()
    audio = load_audio(wav)
    s = segments(asr_pkl)[seg]
    a, b = (s["start"], s["end"]) if t1 <= t0 else (s["start"] + t0, s["start"] + t1)
    wave = seg_wave(audio, a, b)
    from safetensors.torch import save_file
    with torch.inference_mode():
        ref = reference(model, wave)
        emu, maxabs = emulate(model, wave, True)
        exact, _ = emulate(model, wave, False)
    # the emulation without rounding must be the reference function (it validates the emulation)
    check = {k: float((exact[k] - ref[k]).abs().max()) for k in ref}
    out = {"wave": wave[0].contiguous()}
    for k in ref:
        out[f"ref.{k}"] = ref[k].contiguous().float()
        out[f"emu.{k}"] = emu[k].contiguous().float()
    md = provenance(1)
    md.update({"tag": tag, "segment": seg, "t0": a, "t1": b, "samples": int(wave.shape[-1]), "weights_checked": nw,
               "f16_store_maxabs": maxabs, "unrounded_emulation_vs_ref_max": check, "taps": list(ref.keys())})
    os.makedirs(out_dir, exist_ok=True)
    save_file(out, os.path.join(out_dir, f"golden_{tag}.safetensors"), metadata={"meta": json.dumps(md)})
    print(json.dumps({"tag": tag, "samples": md["samples"], "frames": int(ref["emissions"].shape[0]),
                      "emulation_check_max": max(check.values()), "maxabs": maxabs}))


# -------------------------------------------------------------------------------------------- align

class trimmed_char_tails:
    """spirivia-lab liblab/asr.py `trimmed_char_tails` (the rule, its why there): a char's span ends after
    its last frame where its own emission (the wildcard's best non-blank) beats the blank, at least its
    first frame kept, score the mean over the kept frames, starts unchanged; within a word only the
    dictionary chars heard (own emission beats blank on the entry frame or in the span) carry times (the
    rest NaN); with none heard, all its dictionary chars; with no dictionary char, its wildcards."""

    def __enter__(self):
        import whisperx.alignment as wa
        self._wa, self._bt, self._mr = wa, wa.backtrack_beam, wa.merge_repeats
        seen = {}

        def backtrack_beam(trellis, emission, tokens, blank_id=0, beam_width=5):
            seen.update(emission=emission, tokens=tokens, blank=blank_id)
            return self._bt(trellis, emission, tokens, blank_id, beam_width)

        def merge_repeats(path, transcript):
            return merge_repeats_trimmed(path, transcript, seen["emission"], seen["tokens"], seen["blank"])

        wa.backtrack_beam, wa.merge_repeats = backtrack_beam, merge_repeats
        return self

    def __exit__(self, *exc):
        self._wa.backtrack_beam, self._wa.merge_repeats = self._bt, self._mr


def merge_repeats_trimmed(path, transcript, emission, tokens, blank_id):
    from whisperx.alignment import Segment, get_wildcard_emission

    def emitted(t, tok):
        e = emission[t]
        own = e[tok] if tok >= 0 else get_wildcard_emission(e, [tok], blank_id)[0]
        return bool(own > e[blank_id])

    i1, i2 = 0, 0
    segments, heard = [], []
    while i1 < len(path):
        while i2 < len(path) and path[i1].token_index == path[i2].token_index:
            i2 += 1
        tok = tokens[path[i1].token_index]
        k = i2
        while k > i1 + 1 and not emitted(path[k - 1].time_index, tok):
            k -= 1
        t0 = path[i1].time_index
        heard.append(emitted(path[k - 1].time_index, tok) or (t0 > 0 and emitted(t0 - 1, tok)))
        score = sum(path[j].score for j in range(i1, k)) / (k - i1)
        segments.append(Segment(transcript[path[i1].token_index], t0, path[k - 1].time_index + 1, score))
        i1 = i2
    if len(segments) != len(tokens):
        return segments
    # per word ("|"-separated): only its heard dictionary chars carry times; with none heard, all its
    # dictionary chars; with no dictionary char, its wildcards
    w0 = 0
    for i in range(len(tokens) + 1):
        if i == len(tokens) or transcript[i] == "|":
            ks = range(w0, i)
            timed = [k for k in ks if tokens[k] != -1 and heard[k]] or [k for k in ks if tokens[k] != -1] or list(ks)
            for k in ks:
                if k not in timed:
                    segments[k].start = segments[k].end = float("nan")
            w0 = i + 1
    return segments


def align(wav, asr_pkl, out_dir, tag, threads):
    setup(threads)
    import whisperx
    from nltk.data import load as nltk_load
    model, meta, nw = load_model()
    audio = load_audio(wav)
    segs = segments(asr_pkl)
    ems = []
    hook = model.register_forward_hook(lambda m, i, o: ems.append(torch.log_softmax(o.logits, dim=-1)[0].clone()))
    with trimmed_char_tails():
        res = whisperx.align(segs, model, meta, audio, "cpu", return_char_alignments=False)
    hook.remove()
    splitter = nltk_load("tokenizers/punkt/english.pickle")
    spans = [list(splitter.span_tokenize(s["text"])) for s in segs]
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    save_file({f"em{i}": e.contiguous() for i, e in enumerate(ems)}, os.path.join(out_dir, f"align_{tag}.em.safetensors"),
              metadata={"crc": str(gen_crc())})

    def word(w):
        return {"word": w["word"], "start": bits(w.get("start")), "end": bits(w.get("end")), "score": bits(w.get("score"))}

    doc = provenance(threads)
    doc.update({
        "tag": tag, "weights_checked": nw, "dictionary": meta["dictionary"],
        "audio_samples": int(audio.shape[0]),
        "segments_in": [{"start": bits(s["start"]), "end": bits(s["end"]), "text": s["text"]} for s in segs],
        "sentence_spans": spans, "emitted": len(ems),
        "segments_out": [{"text": s["text"], "start": bits(s["start"]), "end": bits(s["end"]), "words": [word(w) for w in s["words"]]} for s in res["segments"]],
        "word_segments": [word(w) for w in res["word_segments"]],
    })
    with open(os.path.join(out_dir, f"align_{tag}.json"), "w") as f:
        json.dump(doc, f)
    np.asarray(audio, dtype="<f4").tofile(os.path.join(out_dir, f"align_{tag}.f32"))
    print(json.dumps({"tag": tag, "segments": len(segs), "emitted": len(ems), "words": len(res["word_segments"])}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "golden":
        golden(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8]))
    elif cmd == "align":
        align(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 1)
    else:
        raise SystemExit(__doc__)
