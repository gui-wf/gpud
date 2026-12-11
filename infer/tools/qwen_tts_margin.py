# The reference talker's first-code margin (top1 - top2 after its logits processors) per frame:
# qwen_tts_margin.py NAME LANG TEXT MAXF FROM (prints frames from FROM - 3 on).
"""Greedy f32 CPU reference for the gpud Qwen3-TTS port.

usage: oracle.py NAME LANGUAGE TEXT
writes $QWEN_TTS_ORACLE_DIR (default ./oracle)/NAME.safetensors: prefill [N,1024] f32 (talker input embeddings), trailing [M,1024],
tts_pad [1024], text_ids, codes [T,16] i64 (greedy, rep penalty 1.05 as HF applies it),
wav [S] f32 (24 kHz, the generated part only), wav_full (ref + generated, uncut).
"""
import sys, json, torch
from safetensors.torch import save_file, load_file
from qwen_tts import Qwen3TTSModel
from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

torch.set_num_threads(4)
SNAP = "/home/guibaeta/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/5d83992436eae1d760afd27aff78a71d676296fc"
name, lang, text = sys.argv[1], sys.argv[2], sys.argv[3]
maxf = int(sys.argv[4]) if len(sys.argv) > 4 else 400
import os
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "voices", "p231.prompt.safetensors")
OUT = os.environ.get("QWEN_TTS_ORACLE_DIR", "oracle")
pr = load_file(P)
from safetensors import safe_open
with safe_open(P, "pt") as f:
    meta = f.metadata()
m = Qwen3TTSModel.from_pretrained(SNAP, device_map="cpu", dtype=torch.float32)
L = []
m.model.talker.codec_head.register_forward_hook(lambda mod, i, o: L.append(o[0, -1].float().clone()))
item = VoiceClonePromptItem(ref_code=pr["ref_code"], ref_spk_embedding=pr["ref_spk_embedding"], x_vector_only_mode=False, icl_mode=True, ref_text=meta["ref_text"])

cap = {}
orig = m.model.talker.generate
def spy(**kw):
    cap["prefill"] = kw["inputs_embeds"][0].detach().clone()
    cap["trailing"] = kw["trailing_text_hidden"][0].detach().clone()
    cap["tts_pad"] = kw["tts_pad_embed"].reshape(-1).detach().clone()
    return orig(**kw)
m.model.talker.generate = spy

codes_out = {}
orig_dec = m.model.speech_tokenizer.decode
def dspy(x):
    codes_out["full"] = x[0]["audio_codes"].clone()
    return orig_dec(x)
m.model.speech_tokenizer.decode = dspy

wavs, sr = m.generate_voice_clone(text=text, language=lang, voice_clone_prompt=[item], do_sample=False, subtalker_dosample=False, max_new_tokens=maxf)
full = codes_out["full"]
gen = full[pr["ref_code"].shape[0]:]
ids = m._tokenize_texts([m._build_assistant_text(text)])[0][0]
wf, _ = orig_dec([{"audio_codes": full}])
if False: save_file({"prefill": cap["prefill"].contiguous(), "trailing": cap["trailing"].contiguous(), "tts_pad": cap["tts_pad"].contiguous(),
           "text_ids": ids.contiguous(), "codes": gen.contiguous(), "wav": torch.from_numpy(wavs[0]).float().contiguous(),
           "wav_full": torch.from_numpy(wf[0]).float().contiguous()},
          f"{OUT}/{name}.safetensors", metadata={"text": text, "language": lang, "sr": str(sr)})
print(json.dumps({"name": name, "prefill": list(cap["prefill"].shape), "trailing": list(cap["trailing"].shape), "frames": gen.shape[0], "audio_s": len(wavs[0]) / sr}))

codes = gen[:, 0].tolist()
for f in range(len(L)):
    l = L[f].clone()
    hist = set(codes[:f])
    for i in hist: l[i] = l[i] * 1.05 if l[i] < 0 else l[i] / 1.05
    l[2048:] = float("-inf"); 
    if f >= 2: l[2150] = L[f][2150]
    t = torch.topk(l, 2)
    if f >= int(sys.argv[5]) - 3: print(f, "top", t.indices.tolist(), "margin %.6f" % float(t.values[0] - t.values[1]), "ref code", codes[f] if f < len(codes) else None)
