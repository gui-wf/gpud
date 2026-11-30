"""References for tests/vad.rs: whisperx's pyannote VAD exactly as the lab runs it (liblab.asr.vad_windows),
with its intermediate values. Run in the lab's venv (whisperx 3.x, pyannote.audio 3.4, torch CPU):

    python tools/pyannote_ref.py AUDIO ID OUTDIR [--perturb N]

AUDIO is any file whisperx.load_audio reads (ffmpeg, 16 kHz mono f32). Writes, little-endian f32:
  ID.audio.f32     the samples
  ID.chunks.f32    torch fp32's chunk outputs [chunks, 293, 3] (the model run by pyannote's Inference)
  ID.chunks64.f32  the same chunks in float64 (model.double()), rounded to f32 only at the end
  ID.agg.f32       pyannote's aggregated scores (after the class max, overlap-add and crop)
  ID.windows.json  the ASR windows [[start, end], ...] in samples
and with --perturb N, for k < N: ID.pK.chunks.f32 / .agg.f32 / .windows.json, the fp32 chunk outputs plus
uniform noise of +-3e-3 (seed k) replayed through the same aggregation, Binarize and merge (they exercise
the host half on other cuts). Prints no transcript content: the files hold only numbers.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("SPIRIVIA_LAB_SCRIPTS", os.path.expanduser("~/familiartools/spirivia-lab/scripts")))
from liblab import asr  # noqa: E402

asr.patch_torch_load()
from whisperx.vads import Pyannote  # noqa: E402

torch.set_num_threads(int(os.environ.get("REF_THREADS", "1")))
path, rid, out = sys.argv[1], sys.argv[2], sys.argv[3]
nperturb = int(sys.argv[sys.argv.index("--perturb") + 1]) if "--perturb" in sys.argv else 0
os.makedirs(out, exist_ok=True)
audio = asr.load_audio(path).astype(np.float32)
audio.tofile(f"{out}/{rid}.audio.f32")

vad = Pyannote(torch.device("cpu"), use_auth_token=None, chunk_size=30, vad_onset=0.500, vad_offset=0.363)
inf = vad.vad_pipeline._segmentation
orig = inf.infer


def run(replay=None):
    """vad_windows with the chunk outputs recorded (or replayed)."""
    rec, pos = [], [0]

    def infer(batch):
        if replay is None:
            o = orig(batch)
        else:
            n = batch.shape[0]
            o = replay[pos[0]:pos[0] + n]
            pos[0] += n
        rec.append(np.array(o))
        return o

    inf.infer = infer
    segs = vad({"waveform": Pyannote.preprocess_audio(audio), "sample_rate": asr.SAMPLE_RATE})
    merged = Pyannote.merge_chunks(segs, 30, onset=0.500, offset=0.363)
    wins = [(int(s["start"] * asr.SAMPLE_RATE), int(s["end"] * asr.SAMPLE_RATE)) for s in merged]
    return np.concatenate(rec), segs.data[:, 0].astype(np.float32), wins


chunks, agg, wins = run()
assert wins == asr.vad_windows(audio), "the replay of liblab.asr.vad_windows differs from it"
chunks.astype("<f4").tofile(f"{out}/{rid}.chunks.f32")
agg.astype("<f4").tofile(f"{out}/{rid}.agg.f32")
json.dump(wins, open(f"{out}/{rid}.windows.json", "w"))

# float64: the same chunks as Inference.slide cuts them (unfold, then the zero-padded last chunk)
m = inf.model.double().eval()
w, s = 80000, 8000
x = torch.from_numpy(audio.astype(np.float64))
n = len(audio)
full = (n - w) // s + 1 if n >= w else 0
starts = [i * s for i in range(full)] + ([full * s] if (n < w or (n - w) % s > 0) else [])
o64 = []
with torch.inference_mode():
    for i in range(0, len(starts), 32):
        b = torch.zeros(len(starts[i:i + 32]), 1, w, dtype=torch.float64)
        for j, st in enumerate(starts[i:i + 32]):
            seg = x[st:st + w]
            b[j, 0, :len(seg)] = seg
        o64.append(m(b).numpy())
o64 = np.concatenate(o64)
assert o64.shape == chunks.shape, (o64.shape, chunks.shape)
o64.astype("<f4").tofile(f"{out}/{rid}.chunks64.f32")
inf.model.float()

for k in range(nperturb):
    rng = np.random.default_rng(k)
    pc = (chunks + rng.uniform(-3e-3, 3e-3, chunks.shape)).astype(np.float32)
    _, pagg, pw = run(replay=pc)
    pc.astype("<f4").tofile(f"{out}/{rid}.p{k}.chunks.f32")
    pagg.astype("<f4").tofile(f"{out}/{rid}.p{k}.agg.f32")
    json.dump(pw, open(f"{out}/{rid}.p{k}.windows.json", "w"))
    print(f"{rid} perturbation {k}: {len(pw)} windows, {sum(a != b for a, b in zip(pw, wins)) + abs(len(pw) - len(wins))} differ from the unperturbed cut")
print(f"{rid}: {len(audio) / 16000:.1f} s, {chunks.shape[0]} chunks, {len(wins)} windows")
