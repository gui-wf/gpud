# SNR of a raw f32 LE decode against a reference safetensors wav: qwen_codec_snr.py REF.safetensors OUT.f32 [key]
import sys, numpy as np
from safetensors.numpy import load_file
ref = load_file(sys.argv[1])[sys.argv[3] if len(sys.argv) > 3 else "wav"]
got = np.fromfile(sys.argv[2], dtype="<f4")
n = min(len(ref), len(got))
e = ref[:n] - got[:n]
snr = 10 * np.log10((ref[:n] ** 2).sum() / max((e ** 2).sum(), 1e-30))
seg = [10 * np.log10((ref[i:i+24000] ** 2).sum() / max((e[i:i+24000] ** 2).sum(), 1e-30)) for i in range(0, n - 24000 + 1, 24000)]
print(f"len ref {len(ref)} got {len(got)} snr {snr:.2f} dB; per second min {min(seg):.1f} [{', '.join(f'{s:.0f}' for s in seg)}]")
