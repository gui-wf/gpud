"""T3 production reference for spirivia-infer Parakeet: NeMo's own EncDecRNNTBPEModel.transcribe of the
pinned .nemo (CPU, eval, greedy_batch = TDT label looping, max_symbols 10), timestamps=True.
Attention as spirivia-infer's policy: full rel_pos while the encoder length is at most 8192 frames,
rel_pos_local_attn [128, 128] above (NeMo's long-form setting). Writes one JSON per wav:
tokens [[id, frame, duration]], words [{word, start, end, start_offset, end_offset}], timing.
Usage: parakeet_nemo.py <out_dir> <wav>... [--attention full|local|auto] [--threads N]"""
import argparse, glob, hashlib, json, os, time, resource, wave
import torch

FULL_MAX = 8192


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("wavs", nargs="+")
    ap.add_argument("--attention", default="auto"); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import nemo, nemo.collections.asr as nemo_asr
    from omegaconf import open_dict
    path = glob.glob(os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub/models--nvidia--parakeet-tdt-0.6b-v3/snapshots/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/parakeet-tdt-0.6b-v3.nemo"))[0]
    m = nemo_asr.models.ASRModel.restore_from(path, map_location="cpu").eval()
    cur = "full"
    for w in a.wavs:
        with wave.open(w) as f: n = f.getnframes()
        frames = n // 160
        for _ in range(3): frames = (frames - 1) // 2 + 1
        att = a.attention if a.attention != "auto" else ("full" if frames <= FULL_MAX else "local")
        if att != cur:
            # NeMo 3.0 change_attention_model rebuilds the attention layers with use_bias=True (not the
            # config's use_bias: false) and loads the old state non-strictly, leaving random biases on
            # q/k/v/out. The checkpoint has no such biases: zero them (the checkpoint's function). The
            # model loads as rel_pos, so full attention is never rebuilt.
            if att == "local" or cur == "local":
                if att == "full": m.change_attention_model("rel_pos")
                else: m.change_attention_model("rel_pos_local_attn", [128, 128])
                with torch.no_grad():
                    for layer in m.encoder.layers:
                        for lin in [layer.self_attn.linear_q, layer.self_attn.linear_k, layer.self_attn.linear_v, layer.self_attn.linear_out]:
                            if lin.bias is not None: lin.bias.zero_()
            cur = att
        r0 = resource.getrusage(resource.RUSAGE_SELF); t0 = time.time()
        with torch.inference_mode():
            h = m.transcribe([w], timestamps=True, batch_size=1, verbose=False)[0]
        t1 = time.time(); r1 = resource.getrusage(resource.RUSAGE_SELF)
        ts = h.timestamp
        toks = [[int(t), int(s), int(d)] for t, s, d in zip(h.y_sequence.tolist() if hasattr(h.y_sequence, "tolist") else h.y_sequence, ts["timestep"], h.token_duration.tolist() if hasattr(h.token_duration, "tolist") else h.token_duration)]
        words = [{"word": x["word"], "start": x["start"], "end": x["end"], "start_offset": x["start_offset"], "end_offset": x["end_offset"]} for x in ts["word"]]
        doc = {"wav": w, "wav_sha": hashlib.sha256(open(w, "rb").read()).hexdigest(), "attention": att, "enc_frames": frames, "nemo": nemo.__version__, "torch": torch.__version__,
               "threads": a.threads, "cpu_s": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime), "wall_s": t1 - t0, "tokens": toks, "words": words,
               "generator_sha": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
        out = os.path.join(a.out, os.path.basename(w).replace(".wav", f".nemo.{att}.json"))
        json.dump(doc, open(out, "w"))
        print(out, len(toks), "tokens", len(words), "words", round(doc["cpu_s"], 1), "cpu-s", flush=True)


if __name__ == "__main__":
    main()
