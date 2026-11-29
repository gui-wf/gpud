"""Pinned reference generator for spirivia-infer's Nemotron-3-Diarization (T1 goldens, T2 teacher-forced
chunk inputs, T3 production logits and segments).

Run with the Nemotron venv (~/.cache/spirivia-lab/venv-nemotron: torch 2.8.0+cpu, transformers at the
commit liblab/diarizers.py pins), offline. Deterministic algorithms on. The generator's CRC32 goes into
every file it writes; the Rust tests refuse a fixture whose CRC differs from this file's (a stale fixture).

  golden <wav> <out.safetensors> [--threads N] [--taps K] [--chunks]
      the production forward of nemotron/diarize.py on <wav> (processor -> model(**inp).logits ->
      extract_speaker_dict), with: the log-mel features and their mask, the embedder output, for the
      first K chunks every encoder layer's output (and the heads after it), with --chunks every chunk's
      encoder input and logits (what T2 feeds the GPU), the final logits and the segments.
  consts <out_dir>
      the feature extractor's constants as f32 files: the slaney mel filter bank [128 x 257] and the
      STFT window (hann 400, periodic=False) zero-padded to 512 the way torch.stft centres it.

Model: nvidia/Nemotron-3-Diarization at revision 52a432672732425e4c19765b9fec9b5810e6f4ba, the
revision liblab/diarizers.py pins. The generator checks that the loaded state dict equals the
safetensors file spirivia-infer packs, bit for bit.
"""
import json, os, struct, subprocess, sys, zlib

import numpy as np
import torch

MODEL = "nvidia/Nemotron-3-Diarization"
REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
SNAP_ST = os.path.expanduser(f"~/.cache/huggingface/hub/models--nvidia--Nemotron-3-Diarization/snapshots/{REVISION}/model.safetensors")
SR = 16000


def gen_crc():
    with open(os.path.abspath(__file__), "rb") as f:
        return zlib.crc32(f.read()) & 0xFFFFFFFF


def provenance(threads):
    import transformers
    return {
        "generator_crc32": gen_crc(), "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": np.__version__, "model": MODEL, "revision": REVISION, "threads": threads,
        "deterministic": True, "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }


def load_audio(path):
    # exactly nemotron/diarize.py's decode
    cmd = ["ffmpeg", "-nostdin", "-threads", "0", "-i", path, "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(SR), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0


def load():
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    kw = {"revision": REVISION, "local_files_only": True}
    proc = AutoProcessor.from_pretrained(MODEL, **kw)
    model = AutoModelForAudioFrameClassification.from_pretrained(MODEL, device_map="cpu", **kw).eval()
    from safetensors.torch import load_file
    st = load_file(SNAP_ST)
    sd = model.state_dict()
    for k, v in st.items():
        if k not in sd:
            raise SystemExit(f"safetensors key {k} not in the loaded model")
        if not torch.equal(sd[k], v):
            raise SystemExit(f"loaded weight {k} differs from {SNAP_ST}")
    if len(st) != len(sd):
        raise SystemExit(f"state dict has {len(sd)} tensors, safetensors {len(st)}")
    return proc, model


def golden(wav, out, threads, taps, chunks):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    proc, model = load()
    x = load_audio(wav)
    tens = {}
    steps = []
    with torch.inference_mode():
        inp = proc(x, sampling_rate=SR).to(model.device, dtype=model.dtype)
        tens["features"] = inp["input_features"][0].contiguous()
        mask = inp["attention_mask"][0]
        # instrument the per-chunk forward of the encoder + heads (model.model), and the classifier
        inner = model.model
        orig = inner.forward
        cur = {}

        def hook_layer(name):
            def f(_m, _i, o):
                if cur.get("tap"):
                    t = o[0] if isinstance(o, tuple) else o
                    tens[f"c{cur['c']}.{name}"] = t[0].contiguous().clone()
            return f

        tower = inner.audio_tower
        hs = [tower.input_layer_norm.register_forward_hook(hook_layer("in_ln"))]
        for i, layer in enumerate(tower.layers):
            hs.append(layer.register_forward_hook(hook_layer(f"layer{i}")))
        hs.append(tower.layer_norm.register_forward_hook(hook_layer("final")))
        hs.append(inner.proj.register_forward_hook(hook_layer("proj")))
        hs.append(inner.upsampler.register_forward_hook(hook_layer("up")))
        hs.append(model.classifier.register_forward_hook(hook_layer("logits")))

        def wrapped(inputs_embeds=None, attention_mask=None, position_ids=None, **kw):
            c = len(steps)
            cur["c"] = c
            cur["tap"] = c < taps
            n = inputs_embeds.shape[1]
            valid = int(attention_mask[0].sum()) if attention_mask is not None else n
            steps.append({"rows": n, "valid_keys": valid})
            if chunks or c < taps:
                tens[f"c{c}.input"] = inputs_embeds[0].contiguous().clone()
            o = orig(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids, **kw)
            if chunks and not cur["tap"]:
                tens[f"c{c}.logits"] = model.classifier(o.last_hidden_state)[0].contiguous().clone()
            return o

        inner.forward = wrapped
        emb = tower.embedder(inp["input_features"])
        tens["embeds"] = emb[0].contiguous()
        logits = model(**inp).logits
        inner.forward = orig
        for h in hs:
            h.remove()
        segs = proc.extract_speaker_dict(logits, inp.attention_mask)[0]
    tens["logits"] = logits[0].contiguous()
    regular = sorted((round(float(s["Start"]), 3), round(float(s["End"]), 3), int(s["Speaker"])) for s in segs if float(s["End"]) > float(s["Start"]))
    meta = provenance(threads)
    meta.update({"samples": int(len(x)), "mask_len": int(mask.sum()), "frames": int(tens["features"].shape[0]), "steps": steps,
                 "taps": taps, "chunks": bool(chunks), "segments": regular,
                 "x_crc32": zlib.crc32(np.ascontiguousarray(x).tobytes()) & 0xFFFFFFFF})
    from safetensors.torch import save_file
    save_file({k: v.float().contiguous() for k, v in tens.items()}, out, metadata={"meta": json.dumps(meta)})
    print(f"{out}: {len(steps)} chunks, {len(regular)} segments, {len(tens)} tensors", file=sys.stderr)


def consts(out_dir):
    proc, _ = load()
    fe = proc.feature_extractor
    mel = fe.mel_filters.to(torch.float32).numpy()  # [257, 128] (mel_filters.T); torch uses mel_filters as [128 x 257]^T^T
    # the extractor computes mel_filters @ magnitudes with self.mel_filters of shape (n_mels? ) - store as [128, 257]
    m = fe.mel_filters
    if m.shape[0] == 128:
        mm = m
    else:
        mm = m.T
    w = torch.hann_window(fe.win_length, periodic=False).to(getattr(torch, fe.mel_filters_dtype)).float()
    left = (fe.n_fft - fe.win_length) // 2
    win = torch.zeros(fe.n_fft)
    win[left:left + fe.win_length] = w
    os.makedirs(out_dir, exist_ok=True)
    mm.to(getattr(torch, fe.mel_filters_dtype)).float().contiguous().numpy().astype("<f4").tofile(os.path.join(out_dir, "mel_128x257.f32"))
    win.numpy().astype("<f4").tofile(os.path.join(out_dir, "window_512.f32"))
    print(f"mel {tuple(mm.shape)}, window left pad {left}, crc {gen_crc():08x}", file=sys.stderr)


def main(argv):
    if argv[0] == "golden":
        threads, taps, chunks = 1, 2, False
        a = argv[1:]
        if "--threads" in a:
            i = a.index("--threads"); threads = int(a[i + 1]); del a[i:i + 2]
        if "--taps" in a:
            i = a.index("--taps"); taps = int(a[i + 1]); del a[i:i + 2]
        if "--chunks" in a:
            a.remove("--chunks"); chunks = True
        golden(a[0], a[1], threads, taps, chunks)
    elif argv[0] == "consts":
        consts(argv[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
