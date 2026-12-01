"""Pinned reference generator for spirivia-infer's granite (granite-embedding-107m-multilingual, fp32 ONNX).

The production model is the ONNX file spirivia-embed loads (nix/models.nix `granite-107m`, pooling "cls",
max_tokens 512); this generator reads that file and its tokenizer.json, nothing else. Run with the lab
venv (onnx 1.21, onnxruntime 1.24, tokenizers 0.22, numpy), offline, one ORT thread. The generator's
CRC32 goes into every file it writes; the Rust tests refuse a fixture whose CRC differs from this file's.

  export <model.onnx> <out.safetensors>
      every initializer under its HF name; MatMul weights transposed to torch Linear layout [out, in].
      Checks that a numpy f64 forward from the exported tensors matches ORT on three texts (cosine and
      max abs on the last hidden state), so the export is the model ORT runs.
  golden <model_dir> <texts.json> <out_dir>
      for each text (a JSON list of strings): its token ids (tokenizer.json, truncation 512, no padding),
      the production model's activations (ORT, fp32, every layer's output LayerNorm, the embedding
      LayerNorm, the final CLS embedding after L2), an f64 numpy forward, and an emulation of
      spirivia-infer's precision plans (emu: F16Store, f16 weights and storage where the GPU program stores
      f16; emu32: the F32 plan in the device's accumulation order, forward_f32plan), plus the max |x| at every f16 storage point. One safetensors file per text.
"""
import json, os, sys, zlib

import numpy as np

HERE = os.path.abspath(__file__)
CRC = zlib.crc32(open(HERE, "rb").read()) & 0xFFFFFFFF
LAYERS, D, H, HD, FF, EPS = 6, 384, 12, 32, 1536, 1e-12


def load_onnx(path):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)
    init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    return m, init


def export_tensors(path):
    m, init = load_onnx(path)
    out = {}
    for n in m.graph.node:
        if n.op_type == "MatMul" and n.input[1] in init:
            # '/encoder/layer.0/attention/self/query/MatMul_output_0' -> encoder.layer.0.attention.self.query.weight
            parts = n.output[0].strip("/").split("/")[:-1]
            name = ".".join(parts) + ".weight"
            out[name] = np.ascontiguousarray(init[n.input[1]].T.astype(np.float32))
    for k, v in init.items():
        if not k.startswith("onnx::"):
            out[k] = np.ascontiguousarray(v.astype(np.float32))
    need = ["embeddings.word_embeddings.weight", "embeddings.position_embeddings.weight", "embeddings.token_type_embeddings.weight"]
    for i in range(LAYERS):
        for s in ["attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "intermediate.dense", "output.dense"]:
            need += [f"encoder.layer.{i}.{s}.weight", f"encoder.layer.{i}.{s}.bias"]
    missing = [k for k in need if k not in out]
    if missing:
        raise SystemExit(f"export: missing {missing[:4]}")
    return out


def tokenizer(model_dir):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    t.no_padding()
    t.enable_truncation(max_length=512)
    return t


def ln(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + x.dtype.type(EPS)) * g + b


def gelu(x):
    from math import erf
    v = np.vectorize(erf, otypes=[np.float64])(x.astype(np.float64) / np.sqrt(2.0))
    return (0.5 * x.astype(np.float64) * (1.0 + v)).astype(x.dtype)


def softmax(s):
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


def forward(w, ids, dt, plan=False, rec=None, fold=None):
    """f64 reference (dt=float64, plan=False) or the F16Store plan's emulation (dt=float32, plan=True).
    The F32 plan's emulation is forward_f32plan."""
    f16 = (lambda a: a.astype(np.float16).astype(dt)) if plan else (lambda a: a)
    fold = plan if fold is None else fold
    W = {k: (f16(v.astype(dt)) if (plan and (k.endswith(".weight") and v.ndim == 2)) else v.astype(dt)) for k, v in w.items()}
    if fold:
        # the plans fold token type 0 into the position table (f32 add, then f16 storage)
        pos = f16(w["embeddings.position_embeddings.weight"].astype(np.float32) + w["embeddings.token_type_embeddings.weight"][0].astype(np.float32)).astype(dt)
    n = len(ids)
    pid = np.arange(n) + 2  # RoBERTa positions: padding_idx (1) + 1 + index, no padding inside a text
    if fold:
        x = W["embeddings.word_embeddings.weight"][ids] + pos[pid]
    else:
        x = (W["embeddings.word_embeddings.weight"][ids] + W["embeddings.token_type_embeddings.weight"][0]) + W["embeddings.position_embeddings.weight"][pid]
    h = ln(x, W["embeddings.LayerNorm.weight"], W["embeddings.LayerNorm.bias"])
    taps = {"emb": h.copy()}
    mx = 0.0

    def st(a):  # an f16 storage point
        nonlocal mx
        mx = max(mx, float(np.abs(a).max()))
        return f16(a)
    for i in range(LAYERS):
        p = f"encoder.layer.{i}."
        last = plan and i == LAYERS - 1
        a = st(h)
        q = st(a @ W[p + "attention.self.query.weight"].T + W[p + "attention.self.query.bias"])
        k = st(a @ W[p + "attention.self.key.weight"].T + W[p + "attention.self.key.bias"])
        v = st(a @ W[p + "attention.self.value.weight"].T + W[p + "attention.self.value.bias"])
        qh, kh, vh = (t.reshape(n, H, HD).transpose(1, 0, 2) for t in (q, k, v))
        s = qh @ kh.transpose(0, 2, 1) * dt(1.0 / np.sqrt(HD))
        o = (softmax(s) @ vh).transpose(1, 0, 2).reshape(n, D)
        o = st(o)
        h1 = ln(o @ W[p + "attention.output.dense.weight"].T + W[p + "attention.output.dense.bias"] + h, W[p + "attention.output.LayerNorm.weight"], W[p + "attention.output.LayerNorm.bias"])
        f = st(gelu(st(h1) @ W[p + "intermediate.dense.weight"].T + W[p + "intermediate.dense.bias"]))
        h = ln(f @ W[p + "output.dense.weight"].T + W[p + "output.dense.bias"] + h1, W[p + "output.LayerNorm.weight"], W[p + "output.LayerNorm.bias"])
        taps[f"attn{i}"] = h1.copy()
        taps[f"layer{i}"] = h.copy()
        _ = last
    cls = h[0].astype(np.float64)
    taps["embedding"] = (cls / max(np.linalg.norm(cls), 1e-12)).astype(dt)
    if rec is not None:
        rec["max_f16"] = mx
    return taps


# ------------------------------------------------------------------------------ F32 plan emulation
# The F32 plan's arithmetic in the device's own accumulation order, so T1 compares the device with the
# plan it implements (as the F16Store emulation does), not with numpy/OpenBLAS, whose blocked sums and
# full-row softmax are a different, more accurate algorithm. Order constants are the 860M's shipped
# schedule (src/tuning/radv-1002-1114.json): gemm_fma PARTS 24 (a K-tile of 16 summed from zero by
# sequential fma, K / 16 / 24 tiles per part, parts added in order), norm WG 128 (strided partials, a
# fixed tree), attn_bidir KC 32 without CHUNK_ACC (keys in order, per-key online softmax), pool WG 256.
# Every f32 operation is one rounding: fma(a, b, c) is a*b+c in f64 (a*b exact there) rounded to f32.
# The device's exp/erf/div/sqrt are implementation-precision; here they are correctly rounded, so this
# is an order emulation, not a bit-exact one.

def _r(x):
    return np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def _fma(a, b, c):
    return _r(a * b + c)


def _gemm_fma(a, w, bias, res=None, gelu_act=False, parts=24):
    m, k = a.shape
    kt_n = (k + 15) // 16
    tpp = (kt_n + parts - 1) // parts
    tot = None
    acc = np.zeros((m, w.shape[0]))
    for kt in range(kt_n):
        for kk in range(kt * 16, min(k, kt * 16 + 16)):
            acc = _fma(a[:, kk:kk + 1], w[None, :, kk], acc)
        if (kt + 1) % tpp == 0 or kt + 1 == kt_n:
            tot = acc if tot is None else _r(tot + acc)
            acc = np.zeros_like(acc)
    y = _r(tot + bias[None, :])
    if gelu_act:
        from math import erf
        e = _r(np.vectorize(erf, otypes=[np.float64])(_r(y * np.float64(np.float32(0.70710678118654752440)))))
        y = _r(_r(0.5 * y) * _r(1.0 + e))
    if res is not None:
        y = _r(y + res)
    return y


def _tree(p):
    # TREE_SUM over WG partials (columns): element t gets t + s for s = WG/2 .. 1
    p = p.copy()
    s = p.shape[1] // 2
    while s > 0:
        p[:, :s] = _r(p[:, :s] + p[:, s:2 * s])
        s //= 2
    return p[:, 0]


def _ln(x, g, b, wg=128):
    rows, w = x.shape
    s = np.zeros((rows, wg))
    for i in range(0, w, wg):
        s = _r(s + x[:, i:i + wg])
    mean = _r(_tree(s) / w)[:, None]
    v = np.zeros((rows, wg))
    for i in range(0, w, wg):
        d = _r(x[:, i:i + wg] - mean)
        v = _fma(d, d, v)
    inv = _r(1.0 / np.sqrt(_r(_r(_tree(v) / w) + np.float64(np.float32(EPS)))))[:, None]
    y = _r(_r(x - mean) * inv)
    return _fma(y, g[None, :], b[None, :])


def _attn(q, k, v, scale):
    # q, k, v [H, n, HD]: one query row per thread, keys in order, per-key online softmax
    hh, n, hd = q.shape
    s = np.zeros((hh, n, n))
    for d in range(hd):
        s = _fma(q[:, :, None, d], k[:, None, :, d], s)
    s = _r(s * scale)
    m = np.full((hh, n), -np.inf)
    l = np.zeros((hh, n))
    o = np.zeros((hh, n, hd))
    with np.errstate(invalid="ignore", over="ignore"):
        for j in range(n):
            sj = s[:, :, j]
            vj = v[:, j, None, :]
            up = sj > m
            corr = _r(np.exp(np.where(up, m - sj, 0.0)))
            e = _r(np.exp(np.where(up, 0.0, sj - m)))
            l = np.where(up, _fma(l, corr, 1.0), _r(l + e))
            o = np.where(up[:, :, None], _fma(o, corr[:, :, None], vj), _fma(e[:, :, None], vj, o))
            m = np.where(up, sj, m)
    return _r(o / l[:, :, None])


def forward_f32plan(w, ids):
    W = {k: v.astype(np.float32).astype(np.float64) for k, v in w.items()}
    pos = _r(W["embeddings.position_embeddings.weight"] + W["embeddings.token_type_embeddings.weight"][0])
    n = len(ids)
    x = _r(W["embeddings.word_embeddings.weight"][ids] + pos[np.arange(n) + 2])
    h = _ln(x, W["embeddings.LayerNorm.weight"], W["embeddings.LayerNorm.bias"])
    taps = {"emb": h}
    scale = np.float64(np.float32(1.0 / np.sqrt(np.float32(HD))))
    for i in range(LAYERS):
        p = f"encoder.layer.{i}."
        lin = lambda nm: (W[p + nm + ".weight"], W[p + nm + ".bias"])
        q, k, v = (_gemm_fma(h, *lin(f"attention.self.{s}")) for s in ("query", "key", "value"))
        qh, kh, vh = (t.reshape(n, H, HD).transpose(1, 0, 2) for t in (q, k, v))
        o = _attn(qh, kh, vh, scale).transpose(1, 0, 2).reshape(n, D)
        h1 = _ln(_gemm_fma(o, *lin("attention.output.dense"), res=h), W[p + "attention.output.LayerNorm.weight"], W[p + "attention.output.LayerNorm.bias"])
        f = _gemm_fma(h1, *lin("intermediate.dense"), gelu_act=True)
        h = _ln(_gemm_fma(f, *lin("output.dense"), res=h1), W[p + "output.LayerNorm.weight"], W[p + "output.LayerNorm.bias"])
        taps[f"attn{i}"], taps[f"layer{i}"] = h1, h
    c = h[0:1]
    s = np.zeros((1, 256))
    s[:, :D - 256] = _fma(c[:, 256:], c[:, 256:], _fma(c[:, :D - 256], c[:, :D - 256], 0.0))
    s[:, D - 256:] = _fma(c[:, D - 256:256], c[:, D - 256:256], 0.0)
    nrm = max(float(_r(np.sqrt(_tree(s)))[0]), 1e-12)
    taps["embedding"] = _r(c[0] / nrm)
    return {k: v.astype(np.float32) for k, v in taps.items()}


TAP_NAMES = ["/embeddings/LayerNorm/Add_1_output_0"] + sum(
    [[f"/encoder/layer.{i}/attention/output/LayerNorm/Add_1_output_0", f"/encoder/layer.{i}/output/LayerNorm/Add_1_output_0"] for i in range(LAYERS)], [])
TAP_KEYS = ["emb"] + sum([[f"attn{i}", f"layer{i}"] for i in range(LAYERS)], [])
# the last layer's output LayerNorm is the graph output "logits" itself
TAP_NAMES[-1] = "logits"


def ort_session(path, taps):
    import onnx
    import onnxruntime as ort
    m = onnx.load(path)
    if taps:
        for t in TAP_NAMES[:-1]:
            m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def ort_run(sess, ids):
    a = np.array([ids], dtype=np.int64)
    outs = sess.run(None, {"input_ids": a, "attention_mask": np.ones_like(a)})
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, outs))


def cmd_export(onnx_path, out):
    from safetensors.numpy import save_file
    w = export_tensors(onnx_path)
    sess = ort_session(onnx_path, False)
    tok = tokenizer(os.path.dirname(onnx_path))
    worst = 0.0
    for text in ["hello world", "Isto é um teste do modelo de embeddings, em português.", "a " * 700]:
        ids = tok.encode(text).ids
        ref = forward(w, ids, np.float64)["layer5"]
        got = ort_run(sess, ids)["logits"][0].astype(np.float64)
        err = float(np.abs(ref - got).max())
        worst = max(worst, err)
        print(f"export check: {len(ids)} tokens, max |f64 - ort| {err:.3e}")
    if worst > 1e-3:
        raise SystemExit(f"export does not reproduce ORT (max {worst})")
    save_file(w, out, metadata={"generator_crc32": str(CRC), "source": os.path.realpath(onnx_path)})


def cmd_golden(model_dir, texts_path, out_dir):
    from safetensors.numpy import save_file
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(model_dir, "model.onnx")
    w = export_tensors(onnx_path)
    sess = ort_session(onnx_path, True)
    tok = tokenizer(model_dir)
    texts = json.load(open(texts_path))
    for j, text in enumerate(texts):
        ids = tok.encode(text).ids
        o = ort_run(sess, ids)
        ref = {k: o[n][0].astype(np.float32) for k, n in zip(TAP_KEYS, TAP_NAMES)}
        cls = o["logits"][0, 0].astype(np.float64)
        ref["embedding"] = (cls / max(np.linalg.norm(cls), 1e-12)).astype(np.float32)
        f64 = forward(w, ids, np.float64)
        rec = {}
        emu = forward(w, ids, np.float32, plan=True, rec=rec)
        emu32 = forward_f32plan(w, ids)
        t = {"ids": np.array(ids, dtype=np.int32)}
        for k in ref:
            t[f"ref.{k}"] = np.ascontiguousarray(ref[k])
            t[f"f64.{k}"] = np.ascontiguousarray(f64[k].astype(np.float32))
            t[f"emu.{k}"] = np.ascontiguousarray(emu[k].astype(np.float32))
            t[f"emu32.{k}"] = np.ascontiguousarray(emu32[k].astype(np.float32))
        meta = {"generator_crc32": str(CRC), "tokens": str(len(ids)), "max_f16": repr(rec["max_f16"]), "index": str(j)}
        save_file(t, os.path.join(out_dir, f"g{j:02}.safetensors"), metadata=meta)
        e = lambda a, b: float(np.abs(a - b).max())
        print(f"g{j:02}: {len(ids)} tokens, max|x| at f16 points {rec['max_f16']:.1f}; layer5 |ort-f64| {e(ref['layer5'], f64['layer5']):.2e} |emu-f64| {e(emu['layer5'], f64['layer5']):.2e}; "
              f"embedding cos(emu, ort) {float(np.dot(emu['embedding'], ref['embedding'])):.7f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["export"]:
        cmd_export(a[1], a[2])
    elif a[:1] == ["golden"]:
        cmd_golden(a[1], a[2], a[3])
    elif a[:1] == ["crc"]:
        print(CRC)
    else:
        raise SystemExit(__doc__)
