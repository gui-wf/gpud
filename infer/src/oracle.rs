//! f64 reference of every kernel (T0), with the error bound each comparison uses. Inputs are the exact
//! values the device sees (already rounded to f16 or f32 storage); the oracle computes in f64, so its
//! own error is negligible against the bounds (it is added anyway: `ORACLE_REL`).
//!
//! Bounds are derived, not fitted: an n-term f32 FMA chain or tree errs by at most n * u * sum|terms|
//! (u = 2^-24, first-order, Higham 3.1); each further f32 op adds u relative; the own transcendentals
//! claim a fixed ulp count each (see `FN_ULPS`); f16 output rounding adds half an f16 ulp (2^-11
//! relative, 2^-25 absolute in the subnormal range). The mutation controls in the tests show the bounds
//! are tight enough to catch an accumulation-type swap and a corrupted input.

pub const U32: f64 = 1.0 / 16777216.0; // 2^-24, f32 unit roundoff
pub const U16: f64 = 1.0 / 2048.0; // 2^-11, f16 unit roundoff
pub const ORACLE_REL: f64 = 1e-15;

/// Claimed accuracy of the own functions in common.glsl, in f32 ulps of the result, for |x| inside
/// their documented ranges: exp, log, tanh, erf, sigmoid, sin/cos (plus an absolute term for sin/cos
/// from the pi/2 reduction, `SINCOS_ABS`).
pub const FN_ULPS: f64 = 4.0;
pub const SINCOS_ABS: f64 = 4.0 * U32;

pub fn ulp32(y: f64) -> f64 {
    let a = y.abs() as f32;
    if a == 0.0 || !a.is_finite() { return f32::from_bits(1) as f64; }
    let next = f32::from_bits(a.to_bits() + 1);
    (next - a) as f64
}

/// Half an f16 ulp of y (the rounding of an f16 store), including the subnormal floor.
pub fn out16(y: f64) -> f64 { (y.abs() * U16).max(1.0 / 33554432.0) }
pub fn out32(y: f64) -> f64 { y.abs() * U32 + 1e-45 }

pub const ACT_NONE: u32 = 0;
pub const ACT_GELU_ERF: u32 = 1;
pub const ACT_SILU: u32 = 2;
pub const ACT_RELU: u32 = 3;
pub const ACT_GELU_TANH: u32 = 4;
pub const ACT_SIGMOID: u32 = 5;

pub fn erf(x: f64) -> f64 { libm::erf(x) }

pub fn act(a: u32, x: f64) -> f64 {
    match a {
        ACT_GELU_ERF => 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2)),
        ACT_SILU => x / (1.0 + (-x).exp()),
        ACT_RELU => x.max(0.0),
        ACT_GELU_TANH => 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh()),
        ACT_SIGMOID => 1.0 / (1.0 + (-x).exp()),
        _ => x,
    }
}

/// Upper bound of |act'| over the reals (GELU erf 1.129, GELU tanh 1.13, SiLU 1.1, sigmoid 0.25).
pub fn act_lip(a: u32) -> f64 { match a { ACT_SIGMOID => 0.25, ACT_NONE | ACT_RELU => 1.0, _ => 1.13 } }

/// Error of the activation itself as computed on the device (own functions plus a few f32 ops).
pub fn act_err(a: u32, x: f64) -> f64 {
    match a {
        ACT_NONE | ACT_RELU => 0.0,
        _ => FN_ULPS * 2.0 * U32 * (act(a, x).abs() + x.abs()) + 1e-44,
    }
}

/// The epilogue of every GEMM-like kernel: y = act(acc * alpha + bias [+ res]) [+ res].
#[derive(Clone, Copy, Debug)]
pub struct Epi { pub alpha: f64, pub act: u32, pub res_first: bool }

impl Epi {
    pub fn plain() -> Epi { Epi { alpha: 1.0, act: ACT_NONE, res_first: false } }
    /// Value and error bound (before the output store) from the exact dot, its sum of |terms|, its
    /// term count, bias and residual.
    pub fn apply(&self, dot: f64, sum_abs: f64, n: usize, bias: f64, res: Option<f64>) -> (f64, f64) {
        let pre = dot * self.alpha + bias + if self.res_first { res.unwrap_or(0.0) } else { 0.0 };
        let mut e = (n as f64 + 2.0) * U32 * sum_abs * self.alpha.abs();
        e += 3.0 * U32 * (pre.abs() + bias.abs() + res.unwrap_or(0.0).abs());
        let y = act(self.act, pre);
        let mut ey = act_lip(self.act) * e + act_err(self.act, pre);
        let y = if !self.res_first { if let Some(r) = res { ey += U32 * (y + r).abs(); y + r } else { y } } else { y };
        (y, ey)
    }
}

/// C = epi(A B^T + bias, res): A m x k (lda), B n x k (ldb). Returns (values, bounds), row-major m x n.
#[allow(clippy::too_many_arguments)]
pub fn gemm(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, bias: Option<&[f32]>, res: Option<(&[f32], usize)>, epi: Epi) -> (Vec<f64>, Vec<f64>) {
    let mut y = vec![0.0; m * n];
    let mut e = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let (mut s, mut sa) = (0.0f64, 0.0f64);
            for t in 0..k { let p = a[i * lda + t] as f64 * b[j * ldb + t] as f64; s += p; sa += p.abs(); }
            let r = res.map(|(r, ld)| r[i * ld + j] as f64);
            let (v, ev) = epi.apply(s, sa, k, bias.map(|b| b[j] as f64).unwrap_or(0.0), r);
            y[i * n + j] = v;
            e[i * n + j] = ev + v.abs() * ORACLE_REL;
        }
    }
    (y, e)
}

/// The same product with every partial sum rounded to f16 (the accumulation-type mutation).
pub fn gemm_f16_accumulate(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize) -> Vec<f64> {
    let mut y = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = half::f16::from_f32(0.0);
            for t in 0..k { s = half::f16::from_f64(s.to_f64() + a[i * lda + t] as f64 * b[j * ldb + t] as f64); }
            y[i * n + j] = s.to_f64();
        }
    }
    y
}

/// LayerNorm of each row: (x - mean) / sqrt(var + eps) * g + b. Bound from the two passes.
pub fn layernorm(rows: usize, w: usize, x: &[f32], ld: usize, g: Option<&[f32]>, bt: Option<&[f32]>, per_row: bool, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let mut y = vec![0.0; rows * w];
    let mut e = vec![0.0; rows * w];
    for r in 0..rows {
        let xs: Vec<f64> = (0..w).map(|i| x[r * ld + i] as f64).collect();
        let mean = xs.iter().sum::<f64>() / w as f64;
        let var = xs.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / w as f64;
        let inv = 1.0 / (var + eps).sqrt();
        let sabs = xs.iter().map(|v| v.abs()).sum::<f64>() / w as f64;
        // mean error (w u sum|x|/w), propagated into every centred value and the variance
        let em = (w as f64 + 2.0) * U32 * sabs;
        let ev = (w as f64 + 3.0) * U32 * var + 2.0 * em * xs.iter().map(|v| (v - mean).abs()).sum::<f64>() / w as f64 + eps * U32;
        let einv_rel = 0.5 * ev / (var + eps) + 4.0 * U32;
        for i in 0..w {
            let (gg, bb) = match (g, bt) {
                (Some(g), Some(b)) => if per_row { (g[r] as f64, b[r] as f64) } else { (g[i] as f64, b[i] as f64) },
                _ => (1.0, 0.0),
            };
            let d = xs[i] - mean;
            let z = d * inv;
            let v = z * gg + bb;
            let ez = (em + U32 * d.abs()) * inv + z.abs() * einv_rel;
            y[r * w + i] = v;
            e[r * w + i] = ez * gg.abs() + 2.0 * U32 * (v.abs() + bb.abs());
        }
    }
    (y, e)
}

/// Softmax attention of one query against keys 0..n: out = sum_j softmax(s)_j v_j, s_j = q.k_j * scale
/// (+ extra_j). Returns (out[d], bound[d]).
pub fn attend(q: &[f64], keys: &[Vec<f64>], vals: &[Vec<f64>], scale: f64, extra: Option<&[f64]>, extra_abs: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let d = vals.first().map(|v| v.len()).unwrap_or(q.len());
    if keys.is_empty() { return (vec![0.0; d], vec![0.0; d]); }
    let n = keys.len();
    let mut s = vec![0.0; n];
    let mut es = vec![0.0; n];
    for j in 0..n {
        let (mut t, mut ta) = (0.0, 0.0);
        for (a, b) in q.iter().zip(&keys[j]) { t += a * b; ta += (a * b).abs(); }
        let ex = extra.map(|x| x[j]).unwrap_or(0.0);
        let exa = extra_abs.map(|x| x[j]).unwrap_or(0.0);
        s[j] = (t + ex) * scale;
        es[j] = ((q.len() as f64 + 2.0) * U32 * (ta + exa) + U32 * (t + ex).abs()) * scale.abs() + U32 * s[j].abs();
    }
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let l: f64 = w.iter().sum();
    let mut out = vec![0.0; d];
    let mut bound = vec![0.0; d];
    // error of each weight: score error (twice: the max shifts too) + exp error + the running
    // rescale chain (one rounding per key in l and in o)
    let max_es = es.iter().cloned().fold(0.0, f64::max);
    for k in 0..d {
        let mut o = 0.0;
        let mut oa = 0.0;
        for j in 0..n { o += w[j] * vals[j][k]; oa += w[j] * vals[j][k].abs(); }
        out[k] = o / l;
        let rel = 2.0 * max_es + (FN_ULPS + 2.0 * n as f64 + 4.0) * U32;
        bound[k] = 2.0 * rel * oa / l + 2.0 * U32 * out[k].abs();
    }
    (out, bound)
}

/// Direct 1-D convolution reference for one output (b, co, t).
#[allow(clippy::too_many_arguments)]
pub fn conv1d_at(x: impl Fn(usize, usize, i64) -> f64, w: &[f32], cin_g: usize, ks: usize, co: usize, g: usize, t: usize, s: usize, p: i64, dil: usize, b: usize) -> (f64, f64, usize) {
    let (mut acc, mut aa) = (0.0, 0.0);
    for ci in 0..cin_g {
        for k in 0..ks {
            let ts = (t * s) as i64 - p + (k * dil) as i64;
            let v = w[(co * cin_g + ci) * ks + k] as f64 * x(b, g * cin_g + ci, ts);
            acc += v;
            aa += v.abs();
        }
    }
    (acc, aa, cin_g * ks)
}

/// Kaldi/whisper style reductions used by K8 and K12: mean and population/unbiased variance.
pub fn mean_var(x: &[f64], unbiased: usize) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let v = x.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / (n - unbiased as f64);
    (m, v)
}

/// The reference ordering of K9's top-k: (logit descending, id ascending), -inf last.
pub fn topk(logits: &[f64], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    ids.truncate(k);
    ids
}

pub fn log_softmax(l: &[f64]) -> (Vec<f64>, f64) {
    let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let s: f64 = l.iter().map(|x| (x - m).exp()).sum();
    let lse = m + s.ln();
    (l.iter().map(|x| x - lse).collect(), lse)
}

// ------------------------------------------------------------------------------------- K16 sincnet

/// leaky_relu and its bound: y > 0 ? y : y * slope (one rounding on the negative side).
pub fn lrelu(y: f64, e: f64, slope: f64) -> (f64, f64) { if y > 0.0 { (y, e) } else { (y * slope, e * slope + U32 * (y * slope).abs()) } }

/// K16 SINCPOOL of one output: max over k < 3 of |gamma / sd * (g[k] - mean * s) + beta * s|, with the
/// bound of its four roundings (div, the two products, the fma).
pub fn sincpool(g3: [f32; 3], mean: f32, sd: f32, gamma: f32, beta: f32, s: f32) -> (f64, f64) {
    let a = gamma as f64 / sd as f64;
    let (ms, bs) = (mean as f64 * s as f64, beta as f64 * s as f64);
    let mut best: (f64, f64) = (f64::NEG_INFINITY, 0.0);
    for g in g3 {
        let d = g as f64 - ms;
        let y = a * d + bs;
        let e = 2.0 * U32 * (a * d).abs() + U32 * a.abs() * ms.abs() + U32 * (a * d).abs() + U32 * bs.abs() + U32 * y.abs() + FN_ULPS * U32 * (a * d).abs();
        // |max(a) - max(b)| <= max |a_k - b_k|: the bound is the largest of the three
        best = (best.0.max(y.abs()), best.1.max(e));
    }
    best
}

/// K16 INORM over t of one channel (time-major rows read by the caller), affine, leaky relu: as
/// `layernorm` (two passes, 8 interleaved partial sums plus a tree: the same first-order bound).
pub fn inorm_lrelu(xs: &[f32], gamma: f32, beta: f32, eps: f64, slope: f64) -> (Vec<f64>, Vec<f64>) {
    let (y, e) = layernorm(1, xs.len(), xs, xs.len(), Some(&[gamma]), Some(&[beta]), true, eps);
    y.iter().zip(&e).map(|(v, b)| lrelu(*v, *b, slope)).unzip()
}

// -------------------------------------------------------------------------------- K17 lstm_seq

/// One LSTM step in f64 from (h, c) for one sequence: z = zin + W h (W [4H, H] row-major), then the K11
/// cell. Returns (h', c', bound h', bound c'): the fma chain over H terms (H u sum|terms|), the gates
/// within FN_ULPS, the cell's roundings (as K11).
pub fn lstm_step(zin: &[f32], w: &[f32], h: &[f64], c: &[f64], hb: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let sg = |x: f64| 1.0 / (1.0 + (-x).exp());
    let mut z = vec![0.0; 4 * hb];
    let mut ez = vec![0.0; 4 * hb];
    for g in 0..4 * hb {
        let mut s = zin[g] as f64;
        let mut sa = s.abs();
        for k in 0..hb { let t = w[g * hb + k] as f64 * h[k]; s += t; sa += t.abs(); }
        z[g] = s;
        ez[g] = (hb as f64 + 1.0) * U32 * sa;
    }
    let eg = (FN_ULPS + 2.0) * 2.0 * U32;
    let (mut hn, mut cn, mut eh, mut ec) = (vec![0.0; hb], vec![0.0; hb], vec![0.0; hb], vec![0.0; hb]);
    for j in 0..hb {
        // sigmoid' <= 1/4, tanh' <= 1: the chain's error moves each gate by at most that much
        let (i, f, g, o) = (sg(z[j]), sg(z[hb + j]), z[2 * hb + j].tanh(), sg(z[3 * hb + j]));
        let (ei, ef, egg, eo) = (0.25 * ez[j] + eg * i, 0.25 * ez[hb + j] + eg * f, ez[2 * hb + j] + eg * g.abs(), 0.25 * ez[3 * hb + j] + eg * o);
        let cv = f * c[j] + i * g;
        let e_c = ef * c[j].abs() + i * egg + ei * g.abs() + U32 * ((f * c[j]).abs() + (i * g).abs() + cv.abs());
        let hv = o * cv.tanh();
        let e_h = o * (e_c + FN_ULPS * 2.0 * U32 * cv.tanh().abs()) + eo * cv.tanh().abs() + U32 * hv.abs();
        hn[j] = hv; cn[j] = cv; eh[j] = e_h + 1e-45; ec[j] = e_c + 1e-45;
    }
    (hn, cn, eh, ec)
}
