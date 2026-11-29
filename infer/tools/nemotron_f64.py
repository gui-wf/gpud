"""Exact-function reference for spirivia-infer's Nemotron T1: the same taps as tools/nemotron_ref.py,
computed in float64, so that the device's error and torch fp32's error are both measured against
(nearly) the exact function rather than against each other.

  f64 <wav> <t1.safetensors> <out.safetensors>
      features (the extractor's steps replayed in float64: preemphasis, centred zero-padded STFT with
      the stored window, power, mel, log(x + 2^-24), mask), embeds of those features, and for every
      chunk tapped in the t1 golden its encoder layers and heads run in float64 on the golden's own
      (fp32) chunk input.

Run with the Nemotron venv, offline. Its CRC32 goes into the file; the Rust test refuses a stale one.
The t1 golden's generator CRC is copied into the metadata as well (the pair must match).
"""
import json, os, sys, zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemotron_ref as ref  # noqa: E402


def crc():
    with open(os.path.abspath(__file__), "rb") as f:
        return zlib.crc32(f.read()) & 0xFFFFFFFF


def features64(fe, x):
    x = torch.tensor(x, dtype=torch.float64)
    y = torch.cat([x[:1], x[1:] - fe.preemphasis * x[:-1]])
    w = torch.hann_window(fe.win_length, periodic=False, dtype=torch.float64)
    st = torch.stft(y, fe.n_fft, hop_length=fe.hop_length, win_length=fe.win_length, window=w, return_complex=True, pad_mode="constant", center=True)
    p = st.real ** 2 + st.imag ** 2
    mel = fe.mel_filters.to(torch.float64) @ p
    lm = torch.log(mel + 2 ** -24).T
    n = lm.shape[0]
    valid = (len(x) + fe.n_fft // 2 * 2 - fe.n_fft) // fe.hop_length
    lm[valid:] = 0
    return lm, n


def main(argv):
    if argv[0] != "f64":
        raise SystemExit(__doc__)
    wav, t1, out = argv[1:4]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    proc, model = ref.load()
    model = model.double()
    from safetensors import safe_open
    g = safe_open(t1, "pt")
    gmeta = json.loads(g.metadata()["meta"])
    x = ref.load_audio(wav)
    tens = {}
    with torch.inference_mode():
        lm, n = features64(proc.feature_extractor, x)
        tens["features"] = lm
        pad = -n % 8
        st = torch.nn.functional.pad(lm, (0, 0, 0, pad)).reshape(-1, 8 * lm.shape[1])
        tens["embeds"] = model.model.audio_tower.embedder.projection(st)
        inner = model.model
        tower = inner.audio_tower
        for c in range(gmeta["taps"]):
            key = f"c{c}.input"
            if key not in g.keys():
                break
            h = g.get_tensor(key).double()[None]
            hs = tower.input_layer_norm(h)
            tens[f"c{c}.in_ln"] = hs[0]
            valid = gmeta["steps"][c]["valid_keys"]
            rows = h.shape[1]
            mask = None
            if valid < rows:
                mask = torch.zeros(1, 1, rows, rows, dtype=torch.float64)
                mask[..., valid:] = float("-inf")
            pos = torch.arange(rows)[None]
            pe = tower.rotary_emb(hs, pos)
            for i, layer in enumerate(tower.layers):
                hs = layer(hs, attention_mask=mask, position_embeddings=pe)
                hs = hs[0] if isinstance(hs, tuple) else hs
                tens[f"c{c}.layer{i}"] = hs[0]
            fin = tower.layer_norm(hs)
            tens[f"c{c}.final"] = fin[0]
            pj = inner.proj(fin)
            tens[f"c{c}.proj"] = pj[0]
            up = inner.upsampler(pj)
            tens[f"c{c}.up"] = up[0]
            tens[f"c{c}.logits"] = model.classifier(up)[0]
    meta = {"generator_crc32": crc(), "t1_generator_crc32": gmeta["generator_crc32"], "torch": torch.__version__, "dtype": "float64"}
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in tens.items()}, out, metadata={"meta": json.dumps(meta)})
    print(f"{out}: {len(tens)} tensors", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
