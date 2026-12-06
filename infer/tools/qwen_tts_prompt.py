# Makes a voice prompt for models/qwen_tts.rs (spike venv with qwen-tts; offline HF snapshot).
# usage: python qwen_tts_prompt.py   (writes p231.prompt.safetensors: ref_code, ref_spk_embedding, metadata)
import json, sys, torch
from qwen_tts import Qwen3TTSModel
from safetensors.torch import save_file
torch.set_num_threads(4)
R = "/home/guibaeta/.claude/jobs/7c3d7fee/tmp/vx/refs/"
ref = [r for r in json.load(open(R + "refs.json")) if r["id"] == "vctk-p231"][0]
m = Qwen3TTSModel.from_pretrained("/home/guibaeta/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/5d83992436eae1d760afd27aff78a71d676296fc", device_map="cpu", dtype=torch.float32)
p = m.create_voice_clone_prompt(ref_audio=R + ref["file"], ref_text=ref["text"], x_vector_only_mode=False)
p = p[0] if isinstance(p, list) else p
import dataclasses
d = dataclasses.asdict(p) if dataclasses.is_dataclass(p) else dict(p)
out = {}
for k, v in d.items():
    v = v[0] if isinstance(v, list) else v
    if torch.is_tensor(v): out[k] = v.contiguous(); print(k, tuple(v.shape), v.dtype)
save_file(out, "p231.prompt.safetensors", metadata={"ref_text": ref["text"], "source": ref["source"], "licence": ref["licence"]})
