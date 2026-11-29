"""Pinned reference generator for spirivia-infer Parakeet-TDT-0.6b-v3 (T1 goldens, T2 step traces).

HF transformers ParakeetForTDT (the HF export of the .nemo at the pinned revision), CPU, eval, run in
float32 and in float64 (the exact-function reference for T1). Writes one safetensors file per input:
  meta (json in the header): revision, transformers/torch versions, threads, ATen capability, sha of
  this file, the wav's sha and sample count, durations, attention mode.
  f32/<tap>, f64/<tap>: features (normalised log-mel, [frames, 128]), sub (subsampling out [T, 1024]),
    layer{i} (encoder layer outputs), encp (encoder_projector [T, 640]).
  trace: [steps, 4] int64 (frame t, token, duration, emitted) of HF greedy TDT in float32.
  steplogits32 / steplogits64: [steps, 8198] the joint logits at every step of that trace (teacher
    forced: the f64 run replays the f32 trace).
Usage: parakeet_ref.py golden <wav> <out> [--layers 0,11,23] [--threads N]
"""
import argparse, hashlib, json, os, sys, wave, zlib
import numpy as np
import torch
from safetensors.torch import save_file

REV = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
REPO = "nvidia/parakeet-tdt-0.6b-v3"


def read_wav(p):
    with wave.open(p, "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == 16000 and w.getsampwidth() == 2, p
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return x


def features64(proc, x):
    """The NeMo / HF feature function in float64 (the exact reference for T1): preemphasis, centre
    zero padding, hann(400, periodic=False) centred in 512, |rfft|^2, the extractor's own slaney filters,
    log(x + 2^-24), per_feature normalisation (unbiased std + 1e-5) over the valid frames."""
    x = x.astype(np.float64)
    y = np.concatenate([x[:1], x[1:] - 0.97 * x[:-1]])
    n = len(y); frames = 1 + n // 160; valid = n // 160
    yp = np.concatenate([np.zeros(256), y, np.zeros(256)])
    w = np.zeros(512); i = np.arange(400); w[56:456] = 0.5 - 0.5 * np.cos(2 * np.pi * i / 399)
    fr = np.stack([yp[f * 160:f * 160 + 512] for f in range(frames)]) * w
    sp = np.fft.rfft(fr, axis=1); pw = sp.real ** 2 + sp.imag ** 2
    fb = proc.feature_extractor.mel_filters.double().numpy().T  # [257, 128]
    lm = np.log(pw @ fb + 2.0 ** -24)
    v = lm[:valid]; mu = v.mean(0); sd = np.sqrt(((v - mu) ** 2).sum(0) / (valid - 1)) + 1e-5
    out = (lm - mu) / sd; out[valid:] = 0.0
    am = (np.arange(frames) < valid)[None]
    return torch.tensor(out[None]), torch.tensor(am)


def run(model, proc, x, dtype, layers, trace=None):
    if dtype == torch.float64:
        f, am = features64(proc, x)
    else:
        feats = proc(x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        f = feats["input_features"].to(dtype)
        am = feats["attention_mask"]
    taps = {"features": f[0].clone()}
    enc = model.encoder
    hooks = []
    hooks.append(enc.subsampling.register_forward_hook(lambda m, i, o: taps.__setitem__("sub", o[0].clone())))
    for li in layers:
        hooks.append(enc.layers[li].register_forward_hook(lambda m, i, o, li=li: taps.__setitem__(f"layer{li}", (o[0] if isinstance(o, tuple) else o)[0].clone())))
    m = model.to(dtype)
    with torch.no_grad():
        eo = m.get_audio_features(input_features=f, attention_mask=am)
        encp = eo.pooler_output[0]
        taps["encp"] = encp.clone()
        L = int(eo.attention_mask.sum(-1)[0]) if eo.attention_mask is not None else encp.shape[0]
        # greedy TDT exactly as ParakeetTDTGenerationMixin (plus NeMo's max-symbols rule, never hit in practice)
        V = model.config.vocab_size
        dec = m.decoder
        H = model.config.decoder_hidden_size
        h = torch.zeros(2, 1, H, dtype=dtype); c = torch.zeros(2, 1, H, dtype=dtype)
        def pred(tok, h, c):
            e = dec.embedding(torch.tensor([[tok]]))
            o, (h2, c2) = dec.lstm(e, (h, c))
            return dec.decoder_projector(o)[0, 0], h2, c2
        g, h, c = pred(model.config.blank_token_id, h, c)
        steps, logits_all = [], []
        t, last_ts, run_ = 0, -1, 0
        si = 0
        while (t < L) if trace is None else (si < len(trace)):
            if trace is not None:
                t = int(trace[si][0])
            lg = m.joint.head(torch.relu(encp[min(t, L - 1)] + g))
            logits_all.append(lg.clone())
            if trace is None:
                k = int(lg[:V].argmax()); d = int(lg[V:].argmax())
                if k == model.config.blank_token_id and d == 0: d = 1
            else:
                k, d = int(trace[si][1]), int(trace[si][2])
            emitted = k != model.config.blank_token_id
            steps.append((t, k, d, int(emitted)))
            tn = t + d
            if emitted:
                g, h, c = pred(k, h, c)
                run_ = run_ + 1 if last_ts == t else 1
                last_ts = t
                if run_ >= 10 and tn == t: tn += 1
            t = tn
            si += 1
    for hk in hooks: hk.remove()
    return taps, steps, torch.stack(logits_all), L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("wav"); ap.add_argument("out")
    ap.add_argument("--layers", default="0,11,23"); ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoProcessor, ParakeetForTDT
    import transformers
    proc = AutoProcessor.from_pretrained(REPO, revision=REV)
    model = ParakeetForTDT.from_pretrained(REPO, revision=REV, torch_dtype=torch.float32).eval()
    layers = [int(v) for v in a.layers.split(",") if v != ""]
    x = read_wav(a.wav)
    t32, steps, lg32, L = run(model, proc, x, torch.float32, layers)
    t64, _, lg64, _ = run(model, proc, x, torch.float64, layers, trace=steps)
    out = {}
    for k, v in t32.items(): out[f"f32/{k}"] = v.float().contiguous()
    for k, v in t64.items(): out[f"f64/{k}"] = v.double().contiguous()
    out["trace"] = torch.tensor(steps, dtype=torch.int64)
    out["steplogits32"] = lg32.float().contiguous()
    out["steplogits64"] = lg64.double().contiguous()
    meta = {"revision": REV, "transformers": transformers.__version__, "torch": torch.__version__, "threads": str(a.threads),
            "aten": os.environ.get("ATEN_CPU_CAPABILITY", "default"), "generator_crc32": str(zlib.crc32(open(__file__, "rb").read())),
            "wav_sha": hashlib.sha256(open(a.wav, "rb").read()).hexdigest(), "samples": str(len(x)), "enc_len": str(L), "layers": a.layers}
    save_file(out, a.out, metadata=meta)
    print(f"{a.out}: {len(steps)} steps, {sum(s[3] for s in steps)} tokens, enc_len {L}")


if __name__ == "__main__":
    main()
