"""Production reference for spirivia-infer's Whisper (T3 task canary, T8 bench).

Runs exactly what the lab's ASR stage runs (whisperx 3.7.4 FasterWhisperPipeline: whisperx VAD +
merge_chunks(30 s), whisperx log-mel with right zero padding to 30 s, CTranslate2 Whisper.generate with
whisperx's default options: beam 5, patience 1, length_penalty 1, max_length 448, suppress_blank,
suppress_tokens [-1], without timestamps, batches of 4 windows in VAD order), and additionally returns
the token ids and scores CT2 already computed (return_scores changes nothing in the search).

  prod_whisper.py windows WAV OUTDIR            VAD windows (sample ranges) + 16 kHz f32 pcm, as whisperx cuts them
  prod_whisper.py decode OUTDIR NAME COMPUTE THREADS [--lang pt]
                                                decode every window, write OUTDIR/NAME.json
  Every mode prints its own cgroup's cpu.stat usage delta (CPU-s), when run in a scope.
"""
import json, os, sys, time

def cg_usage():
    try:
        cg = open("/proc/self/cgroup").read().strip().split("::")[-1]
        for l in open(f"/sys/fs/cgroup{cg}/cpu.stat"):
            if l.startswith("usage_usec"):
                return int(l.split()[1]) / 1e6
    except OSError:
        return None

def main():
    t_cg, t_wall = cg_usage(), time.time()
    mode = sys.argv[1]
    import numpy as np
    import torch
    _orig_load = torch.load  # the lab's own patch (01_transcribe_diarize.py): pyannote configs need it
    def _patched_load(*a, **k):
        k["weights_only"] = False
        return _orig_load(*a, **k)
    torch.load = _patched_load
    import whisperx
    from whisperx.audio import SAMPLE_RATE, N_SAMPLES, log_mel_spectrogram
    if mode == "windows":
        wav, out = sys.argv[2], sys.argv[3]
        os.makedirs(out, exist_ok=True)
        audio = whisperx.load_audio(wav)
        audio.astype("<f4").tofile(os.path.join(out, "pcm.f32"))
        pipe = whisperx.load_model("large-v3-turbo", device="cpu", compute_type="int8", language="pt", threads=4)
        from whisperx.vads import Vad, Pyannote
        if issubclass(type(pipe.vad_model), Vad):
            waveform = pipe.vad_model.preprocess_audio(audio); merge = pipe.vad_model.merge_chunks
        else:
            waveform = Pyannote.preprocess_audio(audio); merge = Pyannote.merge_chunks
        segs = pipe.vad_model({"waveform": waveform, "sample_rate": SAMPLE_RATE})
        segs = merge(segs, 30, onset=pipe._vad_params["vad_onset"], offset=pipe._vad_params["vad_offset"])
        wins = [[int(s["start"] * SAMPLE_RATE), int(s["end"] * SAMPLE_RATE)] for s in segs]
        json.dump({"samples": int(len(audio)), "windows": wins}, open(os.path.join(out, "windows.json"), "w"))
        print(f"{len(wins)} windows, {len(audio) / SAMPLE_RATE:.1f} s")
    elif mode == "decode":
        out, name, compute, threads = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
        lang = sys.argv[sys.argv.index("--lang") + 1] if "--lang" in sys.argv else "pt"
        audio = np.fromfile(os.path.join(out, "pcm.f32"), dtype="<f4")
        wins = json.load(open(os.path.join(out, "windows.json")))["windows"]
        if "--first" in sys.argv: wins = wins[: int(sys.argv[sys.argv.index("--first") + 1])]
        t_load = cg_usage()
        pipe = whisperx.load_model("large-v3-turbo", device="cpu", compute_type=compute, language=lang, threads=threads)
        t_loaded = cg_usage()
        m, tok, o = pipe.model, pipe.tokenizer, pipe.options
        prompt = m.get_prompt(tok, [], without_timestamps=o.without_timestamps, prefix=o.prefix, hotwords=o.hotwords)
        res = []
        for i in range(0, len(wins), 4):
            batch = wins[i:i + 4]
            import torch
            feats = torch.stack([log_mel_spectrogram(audio[a:b], n_mels=m.feat_kwargs.get("feature_size"), padding=N_SAMPLES - audio[a:b].shape[0]) for a, b in batch])
            enc = m.encode(feats.numpy())
            r = m.model.generate(enc, [prompt] * len(batch), beam_size=o.beam_size, patience=o.patience,
                                 length_penalty=o.length_penalty, max_length=m.max_length,
                                 suppress_blank=o.suppress_blank, suppress_tokens=o.suppress_tokens, return_scores=True)
            for (a, b), x in zip(batch, r):
                ids = x.sequences_ids[0]
                res.append({"window": [a, b], "tokens": ids, "score": x.scores[0],
                            "text": tok.tokenizer.decode([t for t in ids if t < tok.eot])})
        t_end = cg_usage()
        json.dump({"prompt": prompt, "compute_type": compute, "threads": threads, "windows": res,
                   "cpu_s_load": (t_loaded - t_load) if t_load is not None else None,
                   "cpu_s_decode": (t_end - t_loaded) if t_end is not None else None,
                   "wall_s": time.time() - t_wall}, open(os.path.join(out, name + ".json"), "w"))
        print(f"{name}: {len(res)} windows, decode cpu-s {t_end - t_loaded if t_end else float('nan'):.2f}")
    if t_cg is not None:
        print(f"cgroup cpu-s total {cg_usage() - t_cg:.2f}, wall {time.time() - t_wall:.1f} s")

if __name__ == "__main__":
    main()
