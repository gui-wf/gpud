"""Pinned reference generator for spirivia-infer's granite (granite-embedding-107m-multilingual, fp32 ONNX).

The production model is the ONNX file spirivia-embed loads (nix/models.nix `granite-107m`, pooling "cls",
max_tokens 512); this generator reads that file and its tokenizer.json, nothing else. Run with the lab
venv (onnx 1.21, onnxruntime 1.24, tokenizers 0.22, numpy), offline, one ORT thread. The generator's
CRC32 goes into every file it writes; the Rust tests refuse a fixture whose CRC differs from this file's.

  export <model.onnx> <out.safetensors>
      every initializer under its HF name; MatMul weights transposed to torch Linear layout [out, in].
      Checks that a numpy f64 forward from the exported tensors matches ORT on three texts (cosine and
      max abs on the last hidden state), so the export is the model ORT runs.
  golden <model_dir> <texts.json> <out_dir> [<tuning.json>]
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
# The F32 plan's arithmetic op for op, as the device runs it, so T1 compares the device with the plan it
# implements (as the F16Store emulation does), not with numpy/OpenBLAS (blocked sums, a full-row softmax:
# a different, more accurate algorithm). Every f32 op is one rounding (RTE): add, sub and mul through f64
# are exact before the one rounding to f32 (53 >= 2 * 24 + 2), fma is exact (_fma). The common.glsl
# functions (div_acc, rcp_acc, rsqrt_acc, sqrt_acc, exp_acc, erf_acc) are ported op for op; their seeds
# are fma sequences (no implementation-precision 1.0 / b or inversesqrt), so this is bit for bit up to
# the summation orders below, which come from the device's tuning table (plan_order), not from here.

_F = np.float32


def _r(x):
    return np.asarray(x, np.float64).astype(_F).astype(np.float64)


def _c(x):  # a GLSL float literal
    return float(_F(x))


def _fma(a, b, c):
    """f32 fma(a, b, c), correctly rounded: a*b is exact in f64; s = a*b + c rounds once in f64, and the
    only case where rounding s again to f32 differs from rounding the exact sum is s on an f32 midpoint,
    decided by the sign of the two-sum error."""
    a, b, c = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64), np.asarray(c, np.float64))
    p = a * b
    s = p + c
    bb = s - p
    err = (p - (s - bb)) + (c - bb)
    r = s.astype(_F)
    d = s - r.astype(np.float64)
    with np.errstate(invalid="ignore"):
        toward = np.where(d > 0, np.inf, -np.inf).astype(_F)
        r2 = np.nextafter(r, toward)
        mid = (d != 0) & (2 * d == r2.astype(np.float64) - r.astype(np.float64)) & (err != 0) & ((err > 0) == (d > 0))
    return np.where(mid, r2, r).astype(np.float64)


def _ldexp(x, n):
    return np.ldexp(np.asarray(x, np.float64), n.astype(np.int64) if hasattr(n, "astype") else n).astype(_F).astype(np.float64)


def _rcp_acc(b):
    b = np.asarray(b, np.float64)
    m, ex = np.frexp(np.abs(b))
    r = _fma(_c(-1.8823529411764706), m, _c(2.8235294117647059))
    for _ in range(3):
        r = _fma(r, _fma(-m, r, 1.0), r)
    r = _ldexp(r, -ex)
    r = np.where(b < 0, -r, r)
    e = _fma(-b, r, 1.0)
    return _fma(r, e, r)


def _div_acc(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64))
    if np.any(b == 0) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise SystemExit("div_acc: special operand (not emulated)")
    r = _rcp_acc(b)
    q = _r(a * r)
    rem = _fma(-b, q, a)
    return _fma(rem, r, q)


def _rsqrt_seed(x):
    m, ex = np.frexp(np.asarray(x, np.float64))
    odd = (ex & 1) != 0
    m = np.where(odd, _r(0.5 * m), m)
    ex = np.where(odd, ex + 1, ex)
    r = _fma(_fma(_c(1.6384663581848145), m, _c(-3.2851409912109375)), m, _c(2.670743465423584))
    hm = _r(0.5 * m)
    for _ in range(3):
        r = _fma(r, _fma(_r(-hm * r), r, 0.5), r)
    return _ldexp(r, -(ex // 2))


def _rsqrt_acc(x):
    x = np.asarray(x, np.float64)
    if np.any(x <= 0) or not np.all(np.isfinite(x)):
        raise SystemExit("rsqrt_acc: special operand (not emulated)")
    r = _rsqrt_seed(x)
    hx = _r(0.5 * x)
    for _ in range(2):
        r = _fma(r, _fma(_r(-hx * r), r, 0.5), r)
    return r


def _sqrt_acc(x):
    x = np.asarray(x, np.float64)
    if np.any(x <= 0) or not np.all(np.isfinite(x)):
        raise SystemExit("sqrt_acc: special operand (not emulated)")
    r = _rsqrt_seed(x)
    h = _r(0.5 * r)
    s = _r(x * r)
    return _fma(_fma(-s, s, x), h, s)


def _exp_acc(x):
    x = np.asarray(x, np.float64)
    big, small = x > 88.72283935546875, x < -103.97283935546875
    xs = np.where(big | small | np.isnan(x), 0.0, x)
    n = np.rint(_r(xs * _c(1.44269504088896341)))
    r = _fma(n, -0.693359375, xs)
    r = _fma(n, _c(2.12194440e-4), r)
    p = np.full_like(r, _c(1.9875691500E-4))
    for k in (1.3981999507E-3, 8.3334519073E-3, 4.1665795894E-2, 1.6666665459E-1, 5.0000001201E-1):
        p = _fma(p, r, _c(k))
    y = _r(_fma(p, _r(r * r), r) + 1.0)
    ni = n.astype(np.int64)
    h = np.fix(ni / 2).astype(np.int64)
    out = _ldexp(_ldexp(y, h), ni - h)
    return np.where(big, np.inf, np.where(small, 0.0, np.where(np.isnan(x), x, out)))


def _erfc_big(x):
    x = np.asarray(x, np.float64)
    hi = (x.astype(_F).view(np.uint32) & np.uint32(0xFFFFF000)).view(_F).astype(np.float64)
    z = _r(_exp_acc(_r(-hi * hi)) * _exp_acc(_r(-_r(x - hi) * _r(x + hi))))
    q = _rcp_acc(x)
    y = _r(q * q)
    k1 = (2.326819970068386E-2, -1.387039388740657E-1, 3.687424674597105E-1, -5.824733027278666E-1, 6.210004621745983E-1,
          -4.944515323274145E-1, 3.404879937665872E-1, -2.741127028184656E-1, 5.638259427386472E-1)
    k2 = (-1.047766399936249E+1, 1.297719955372516E+1, -7.495518717768503E+0, 2.921019019210786E+0, -1.015265279202700E+0,
          4.218463358204948E-1, -2.820767439740514E-1, 5.641895067754075E-1)
    out = []
    for ks in (k1, k2):
        p = np.full_like(y, _c(ks[0]))
        for k in ks[1:]:
            p = _fma(p, y, _c(k))
        out.append(_r(_r(z * q) * p))
    return np.where(x > 10.0, 0.0, np.where(x < 2.0, out[0], out[1]))


def _erf_acc(x):
    x = np.asarray(x, np.float64)
    a = np.abs(x)
    big = a > 1.0
    rb = _r(1.0 - _erfc_big(np.where(big, a, 2.0)))
    z = _r(x * x)
    p = np.full_like(x, _c(7.853861353153693E-5))
    for k in (-8.010193625184903E-4, 5.188327685732524E-3, -2.685381193529856E-2, 1.128358514861418E-1, -3.761262582423300E-1, 1.128379165726710E+0):
        p = _fma(p, z, _c(k))
    return np.where(big, np.where(x < 0, -rb, rb), _r(x * p))


def _gemm_fma(a, w, bias, order, res=None, gelu_act=False):
    o = dict(order)
    parts, gt = o.get(2, 1), o.get(11, 0)
    if gt:
        raise SystemExit(f"gemm_fma GT {gt}: not emulated")
    m, k = a.shape
    kt_n = (k + 15) // 16
    tpp = (kt_n + parts - 1) // parts
    tot = None
    acc = np.zeros((m, w.shape[0]))
    for kt in range(kt_n):
        for kk in range(kt * 16, min(k, kt * 16 + 16)):
            acc = _fma(a[:, kk:kk + 1], w[None, :, kk], acc)
        if parts > 1 and ((kt + 1) % tpp == 0 or kt + 1 == kt_n):
            tot = acc if tot is None else _r(tot + acc)
            acc = np.zeros_like(acc)
    if parts == 1:
        tot = acc
    y = _r(tot + bias[None, :])  # epilogue: acc * 1.0, + bias, act, + res
    if gelu_act:
        e = _erf_acc(_r(y * _c(0.70710678118654752440)))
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


def _ln(x, g, b, order):
    wg = dict(order)[0]
    rows, w = x.shape
    s = np.zeros((rows, wg))
    for i in range(0, w, wg):
        n = min(wg, w - i)
        s[:, :n] = _r(s[:, :n] + x[:, i:i + n])
    mean = _div_acc(_tree(s), float(w))[:, None]
    v = np.zeros((rows, wg))
    for i in range(0, w, wg):
        n = min(wg, w - i)
        d = _r(x[:, i:i + n] - mean)
        v[:, :n] = _fma(d, d, v[:, :n])
    inv = _rsqrt_acc(_r(_div_acc(_tree(v), float(w)) + _c(EPS)))[:, None]
    y = _r(_r(x - mean) * inv)
    return _fma(y, g[None, :], b[None, :])


def _attn(q, k, v, scale, order):
    o = dict(order)
    if o.get(6, 0):
        raise SystemExit("attn_bidir CHUNK_ACC: not emulated")
    # q, k, v [H, n, HD]: one query row per thread, keys in order (KC chunks do not change the order
    # without CHUNK_ACC), per-key online softmax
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
            corr = _exp_acc(np.where(up, _r(m - sj), 0.0))
            e = _exp_acc(np.where(up, 0.0, _r(sj - m)))
            l = np.where(up, _fma(l, corr, 1.0), _r(l + e))
            o = np.where(up[:, :, None], _fma(o, corr[:, :, None], vj), _fma(e[:, :, None], vj, o))
            m = np.where(up, sj, m)
    return _div_acc(o, np.broadcast_to(l[:, :, None], o.shape))


BUCKET_LEN = [16, 32, 64, 128, 256, 512]


def plan_order(tuning, n):
    """The orders the device's schedule picks for this text's program, from its tuning table (the
    record of the device under test). A key the table lacks is an error: the emulation must not guess."""
    tab = {e["key"]: e for e in json.load(open(tuning))["entries"]}
    blen = next(b for b in BUCKET_LEN if b >= n)

    def get(key, kernel):
        e = tab.get(key)
        if e is None or e["kernel"] != kernel:
            raise SystemExit(f"{os.path.basename(tuning)}: {key} is not a {kernel} entry ({e and e['kernel']})")
        return [list(x) for x in e["order"]]
    g = lambda act, res, nn, kk: get(f"gemm|0={act},1=1,2={res},3=0,4=1,5=1,6=1,7=1,8=0,9=0,10=0,11=0,12=0|{nn},{kk},1", "gemm_fma")
    return {"gemm.qkv": g(0, 0, 3 * D, D), "gemm.o": g(0, 1, D, D), "gemm.fc1": g(1, 0, FF, D), "gemm.fc2": g(0, 1, D, FF),
            "norm": get(f"norm|1=0,2=1,3=1|{D}", "norm"), "attn": get(f"attn_bidir|1={HD},3=1,4=1,5=1|{blen}", "attn_bidir")}


def forward_f32plan(w, ids, order):
    W = {k: v.astype(np.float32).astype(np.float64) for k, v in w.items()}
    pos = _r(W["embeddings.position_embeddings.weight"] + W["embeddings.token_type_embeddings.weight"][0])
    n = len(ids)
    x = _r(W["embeddings.word_embeddings.weight"][ids] + pos[np.arange(n) + 2])
    ln = lambda x, nm: _ln(x, W[nm + ".weight"], W[nm + ".bias"], order["norm"])
    h = ln(x, "embeddings.LayerNorm")
    taps = {"emb": h}
    scale = _c(1.0 / np.sqrt(np.float32(HD)))
    for i in range(LAYERS):
        p = f"encoder.layer.{i}."
        lin = lambda nm: (W[p + nm + ".weight"], W[p + nm + ".bias"])
        q, k, v = (_gemm_fma(h, *lin(f"attention.self.{s}"), order["gemm.qkv"]) for s in ("query", "key", "value"))
        qh, kh, vh = (t.reshape(n, H, HD).transpose(1, 0, 2) for t in (q, k, v))
        o = _attn(qh, kh, vh, scale, order["attn"]).transpose(1, 0, 2).reshape(n, D)
        h1 = ln(_gemm_fma(o, *lin("attention.output.dense"), order["gemm.o"], res=h), p + "attention.output.LayerNorm")
        f = _gemm_fma(h1, *lin("intermediate.dense"), order["gemm.fc1"], gelu_act=True)
        h = ln(_gemm_fma(f, *lin("output.dense"), order["gemm.fc2"], res=h1), p + "output.LayerNorm")
        taps[f"attn{i}"], taps[f"layer{i}"] = h1, h
    # pool MODE 2 (WG 256, fixed): thread t sums fma(v, v) over t, t + 256; tree; max(sqrt, eps); div
    c = h[0:1]
    s = np.zeros((1, 256))
    s[:, :D - 256] = _fma(c[:, 256:], c[:, 256:], _fma(c[:, :D - 256], c[:, :D - 256], 0.0))
    s[:, D - 256:] = _fma(c[:, D - 256:256], c[:, D - 256:256], 0.0)
    nrm = np.maximum(_sqrt_acc(_tree(s)), _c(1e-12))
    taps["embedding"] = _div_acc(c[0], np.broadcast_to(nrm, c[0].shape))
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


def cmd_golden(model_dir, texts_path, out_dir, tuning):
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
        order = plan_order(tuning, len(ids))
        emu32 = forward_f32plan(w, ids, order)
        t = {"ids": np.array(ids, dtype=np.int32)}
        for k in ref:
            t[f"ref.{k}"] = np.ascontiguousarray(ref[k])
            t[f"f64.{k}"] = np.ascontiguousarray(f64[k].astype(np.float32))
            t[f"emu.{k}"] = np.ascontiguousarray(emu[k].astype(np.float32))
            t[f"emu32.{k}"] = np.ascontiguousarray(emu32[k].astype(np.float32))
        meta = {"generator_crc32": str(CRC), "tokens": str(len(ids)), "max_f16": repr(rec["max_f16"]), "index": str(j),
                "tuning": os.path.basename(tuning), "plan_order": json.dumps(order)}
        save_file(t, os.path.join(out_dir, f"g{j:02}.safetensors"), metadata=meta)
        e = lambda a, b: float(np.abs(a - b).max())
        print(f"g{j:02}: {len(ids)} tokens, max|x| at f16 points {rec['max_f16']:.1f}; layer5 |ort-f64| {e(ref['layer5'], f64['layer5']):.2e} |emu-f64| {e(emu['layer5'], f64['layer5']):.2e}; "
              f"embedding cos(emu, ort) {float(np.dot(emu['embedding'], ref['embedding'])):.7f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["export"]:
        cmd_export(a[1], a[2])
    elif a[:1] == ["golden"]:
        cmd_golden(a[1], a[2], a[3], a[4] if len(a) > 4 else os.path.join(os.path.dirname(HERE), "..", "src", "tuning", "radv-1002-1114.json"))
    elif a[:1] == ["crc"]:
        print(CRC)
    else:
        raise SystemExit(__doc__)
