"""Pinned reference generator for spirivia-infer's resnet293 (T1 goldens).

Run with the lab venv (onnxruntime 1.24.4, torch/torchaudio 2.8.0+cpu), one thread. The production path is
scripts/08_speaker_id.py of the lab (imported, not copied): `wespeaker_fbank` (80-bin Kaldi fbank on
int16-scaled audio, CMN) and the WeSpeaker resnet293-LM ONNX under onnxruntime's CPU provider. The
generator's CRC32 goes into every file it writes; the Rust tests refuse a fixture whose CRC differs.

  golden <wav16k.f32> <out_dir> <tag> <t0> <t1>
      one window [t0, t1) seconds of a 16 kHz mono f32 little-endian file (whisperx.load_audio output):
      the samples, the production fbank, and ORT's activations at the taps (stem, each layer's last block,
      pooled stats, embedding), all f32, plus max |x| over every Conv/Relu/Add output (the f16 range check).
  emulate <out_dir> <tag>
      the precision plan of spirivia-infer's program in numpy on the golden's production fbank: f16
      weights, f16 storage at the program's storage points (input features, every conv output, the pooled
      stats), f32 arithmetic, the embedding f32; writes <tag>.emu.<tap>.f32 for every tap (T1's yardstick:
      the device's error against ORT must stay within 1.25x of the plan's own).
  audio <src> <dst.f32>
      whisperx.load_audio(src) as raw f32 (what 08 embeds).
"""
import importlib.util, json, os, sys, zlib

import numpy as np

LAB = os.path.expanduser("~/familiartools/spirivia-lab")
ONNX = os.path.join(LAB, "models/wespeaker-resnet293/voxceleb_resnet293_LM.onnx")
SR = 16000
# tap name -> ONNX value (the last Relu of the stem and of each layer; the pooled concat; the output)
LAYER_BLOCKS = [10, 20, 64, 3]


def gen_crc():
    with open(os.path.abspath(__file__), "rb") as f:
        return zlib.crc32(f.read()) & 0xFFFFFFFF


def prod():
    sys.path.insert(0, os.path.join(LAB, "scripts"))
    spec = importlib.util.spec_from_file_location("speaker_id_08", os.path.join(LAB, "scripts/08_speaker_id.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def taps(model):
    """Ordered tap names from the graph: relu after stem, after each block; pool concat; embs."""
    relus = [n.output[0] for n in model.graph.node if n.op_type == "Relu"]
    # stem relu, then per block 3 relus (conv1, conv2, out) -> block outputs are every third after the stem
    blocks = relus[1:]
    assert len(blocks) == 3 * sum(LAYER_BLOCKS), len(blocks)
    out = {"stem": relus[0]}
    k = 0
    for li, nb in enumerate(LAYER_BLOCKS):
        for bi in range(nb):
            if bi == 0 or bi == nb - 1:
                out[f"l{li}b{bi}"] = blocks[3 * (k + bi) + 2]
        k += nb
    concat = [n.output[0] for n in model.graph.node if n.op_type == "Concat"]
    out["pool"] = concat[-1]
    out["embs"] = model.graph.output[0].name
    return out


def session(model, extra):
    import onnx
    import onnxruntime as ort
    m = onnx.ModelProto()
    m.CopyFrom(model)
    have = {o.name for o in m.graph.output}
    for name in extra:
        if name not in have:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def golden(wav, out_dir, tag, t0, t1):
    import onnx, onnxruntime
    p = prod()
    audio = np.fromfile(wav, dtype="<f4")
    i0, i1 = int(round(t0 * SR)), min(len(audio), int(round(t1 * SR)))
    x = audio[i0:i1]
    feats = p.wespeaker_fbank(x)
    model = onnx.load(ONNX)
    tp = taps(model)
    every = [n.output[0] for n in model.graph.node if n.op_type in ("Conv", "Relu", "Add")]
    sess = session(model, list(tp.values()) + every)
    names = [o.name for o in sess.get_outputs()]
    res = dict(zip(names, sess.run(None, {"feats": feats})))
    # production's own call (its unmodified session, its thread count) is the reference embedding; the
    # tapped session (extra outputs block some ORT fusions, one thread) only supplies the taps
    ref = p.embed_window_onnx(x)
    te = res[tp["embs"]].reshape(-1)
    tap_cos = float(np.dot(ref, te) / np.linalg.norm(ref) / np.linalg.norm(te))
    os.makedirs(out_dir, exist_ok=True)
    meta = {"generator_crc32": gen_crc(), "onnxruntime": onnxruntime.__version__, "onnx": ONNX, "tag": tag,
            "samples": int(len(x)), "frames": int(feats.shape[1]), "taps": {}, "max_abs_all": float(max(np.abs(res[n]).max() for n in every)),
            "prod_threads": int(os.environ.get("OMP_NUM_THREADS", "4")), "tap_vs_prod_cos": tap_cos,
            "tap_vs_prod_maxdiff": float(np.abs(ref - te).max())}
    ref.astype("<f4").tofile(os.path.join(out_dir, f"{tag}.embs_prod.f32"))
    x.astype("<f4").tofile(os.path.join(out_dir, f"{tag}.wave.f32"))
    feats[0].astype("<f4").tofile(os.path.join(out_dir, f"{tag}.feats.f32"))
    for k, name in tp.items():
        a = np.asarray(res[name], dtype=np.float32)
        a.astype("<f4").tofile(os.path.join(out_dir, f"{tag}.{k}.f32"))
        meta["taps"][k] = {"shape": list(a.shape), "max_abs": float(np.abs(a).max())}
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(tag, meta["samples"], meta["frames"], "max|x|", round(meta["max_abs_all"], 2), "tap/prod cos", tap_cos, meta["tap_vs_prod_maxdiff"])


def h(x):
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def conv_emu(x, w, b, stride, pad):
    """x [C, F, T] f32 (f16 values), w [O, C, k, k]: f32 sums of f16 products, + bias."""
    c, f, t = x.shape
    o, _, k, _ = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    fo, to = (f + 2 * pad - k) // stride + 1, (t + 2 * pad - k) // stride + 1
    cols = np.empty((c, k, k, fo, to), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            cols[:, i, j] = xp[:, i:i + stride * fo:stride, j:j + stride * to:stride]
    y = h(w).reshape(o, -1) @ cols.reshape(c * k * k, fo * to)
    return y.reshape(o, fo, to) + b[:, None, None]


def emulate(out_dir, tag):
    import onnx
    from onnx import numpy_helper
    with open(os.path.join(out_dir, f"{tag}.json")) as f:
        meta = json.load(f)
    model = onnx.load(ONNX)
    init = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in model.graph.initializer}
    convs = [n for n in model.graph.node if n.op_type == "Conv"]
    feats = np.fromfile(os.path.join(out_dir, f"{tag}.feats.f32"), dtype="<f4").reshape(-1, 80)
    x = h(feats.T[None])  # [1, F, T]
    attr = lambda n, k: [a for a in n.attribute if a.name == k][0].ints
    it = iter(convs)
    def c(x, relu=True, res=None):
        n = next(it)
        y = conv_emu(x, init[n.input[1]], init[n.input[2]], attr(n, "strides")[0], attr(n, "pads")[0])
        if res is not None:
            y = y + res
        return h(np.maximum(y, 0) if relu else y)
    out = {}
    x = c(x)
    out["stem"] = x
    for li, nb in enumerate(LAYER_BLOCKS):
        for bi in range(nb):
            h1 = c(x)
            h2 = c(h1)
            n3 = next(it)
            y3 = conv_emu(h2, init[n3.input[1]], init[n3.input[2]], 1, 0)
            sc = c(x, relu=False) if bi == 0 else x
            x = h(np.maximum(y3 + sc, 0))
            if bi == 0 or bi == nb - 1:
                out[f"l{li}b{bi}"] = x
    mean = x.mean(axis=-1, dtype=np.float32)
    var = ((x - mean[..., None]) ** 2).sum(axis=-1, dtype=np.float32) / np.float32(x.shape[-1] - 1)
    std = np.sqrt(var + np.float32(1e-7))
    pooled = h(np.concatenate([mean.reshape(-1), std.reshape(-1)]))
    out["pool"] = pooled[None]
    gemm = [n for n in model.graph.node if n.op_type == "Gemm"][0]
    emb = h(init[gemm.input[1]]) @ pooled + (init[gemm.input[2]].astype(np.float64) - init["mean_vec"]).astype(np.float32)
    out["embs"] = emb[None].astype(np.float32)
    for k, v in out.items():
        assert list(np.asarray(v)[None].shape if v.ndim == 3 else v.shape) == meta["taps"][k]["shape"], k
        np.asarray(v, dtype=np.float32).astype("<f4").tofile(os.path.join(out_dir, f"{tag}.emu.{k}.f32"))
    meta["emulated"] = True
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(tag, "emulated")


def audio(src, dst):
    p = prod()
    np.asarray(p.load_audio_16k(__import__("pathlib").Path(src)), dtype="<f4").tofile(dst)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "golden":
        golden(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), float(sys.argv[6]))
    elif cmd == "emulate":
        emulate(sys.argv[2], sys.argv[3])
    elif cmd == "audio":
        audio(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
