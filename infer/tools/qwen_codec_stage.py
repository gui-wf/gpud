# The codec stage check: the reference pre_transformer output vs gpud's QWEN_CODEC_TAP dump.
import json, torch, numpy as np
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model
torch.set_num_threads(4)
SNAP = "/home/guibaeta/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots/5d83992436eae1d760afd27aff78a71d676296fc/speech_tokenizer"
dec = Qwen3TTSTokenizerV2Model.from_pretrained(SNAP, dtype=torch.float32).eval().decoder
j = json.load(open("oracle/en2.codes.json"))
codes = torch.tensor(j["context"] + j["codes"]).T.unsqueeze(0)
with torch.no_grad():
    q = dec.quantizer.decode(codes)
    h = dec.pre_conv(q).transpose(1, 2)
    t = dec.pre_transformer(inputs_embeds=h).last_hidden_state[0].numpy()
mine = np.fromfile("tap.f32", "<f4").reshape(-1, 1024); t = t[-mine.shape[0]:]
e = mine - t
print("transformer out: rel err %.3e" % (np.sqrt((e ** 2).sum() / (t ** 2).sum())))
per = np.sqrt((e ** 2).sum(1) / (t ** 2).sum(1))
print("per frame (first 10, every 20th):", per[:10].round(5), per[::20].round(5))
