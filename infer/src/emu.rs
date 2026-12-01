//! Bit-exact emulation of the lanes-order kernels (gemv_rows, gemm_fma): every fma, add, mul and
//! conversion in the kernel's own order, so device bytes can be checked bit for bit against Rust on any
//! device and float environment (synthesis 3.5, "Exact").
//!
//! Exact means: given the same inputs, the same output bytes, except that a NaN output only claims to be
//! a NaN (NaN payloads are not specified by SPIR-V). Exactness rests on fma, add, mul and the f16/f32
//! conversions being correctly rounded (RTE, which every module requests). Activations built on an
//! implementation-precision op are refused, not guessed:
//! - NONE, RELU: Exact (RELU of a NaN is refused at run time: SPIR-V FMax leaves it undefined);
//! - GELU_ERF (erfc_big calls rcp_acc), SILU (div_acc), GELU_TANH (tanh_acc calls div_acc), SIGMOID
//!   (rcp_acc): Native. rcp_acc starts from `1.0 / b`, whose precision Vulkan bounds only loosely, and
//!   the Newton step does not make it correctly rounded, so its bits are the device's.
//!
//! The f16 store is the SPIR-V one (the f32 result, then an RTE conversion: two roundings). RADV's
//! compiler folded the last f32 add into the conversion (one v_fma_mixlo_f16, one rounding), which
//! moved an f16 tie by 1 ulp (860M, t0_emu, gemm_fma bias add). So the kernels store through the
//! conversion the device's open-time probe measured exact (`caps::F16Store`: the plain convert, the
//! convert behind an integer fence, or the integer RTE of kernels/store_f16.glsl); the emulator was
//! right and the kernel is what changed.
//!
//! `Fma` is a parameter: SPIR-V does not require GLSL.std.450 Fma to be fused, and lavapipe splits it
//! (a rounded product, then a rounded add; MEASURED: every t0_emu run matches the split model there).
//! `Caps::fma` is probed at open and `Caps::float_env` gives the environment to emulate.
//!
//! What does NOT enter a row's bits, and so is not a parameter: gemv_rows HW (subgroup shuffle vs shared
//! memory levels: same pairing, same operand order), WG_X, RMAX, R and the other rows; gemm_fma TM and
//! TN; dispatch splits along M or N.

/// How the device treats f32 denormals in arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denorm {
    /// DenormPreserve (Strict flavor; RADV).
    Preserve,
    /// Flush (NoDenorm flavor; lavapipe runs with x86 MXCSR DAZ | FTZ): a denormal operand of fma, add
    /// or mul reads as a zero of its sign, and a result that is tiny after rounding (x86 detects
    /// tininess after rounding) becomes a zero of its sign. Loads, stores, shared memory, shuffles and
    /// the f16 -> f32 conversion (whose results are never f32 denormals) are moves and do not flush.
    Flush,
}

pub use crate::caps::Fma;

/// The float environment a module runs under. Rounding is RTE everywhere (all flavors request it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatEnv {
    pub denorm: Denorm,
    pub fma: Fma,
    /// The f32 -> f16 store flushes f16 denormal results to zero (sign kept).
    pub f16_store_flush: bool,
}

impl FloatEnv {
    pub const PRESERVE: FloatEnv = FloatEnv { denorm: Denorm::Preserve, fma: Fma::Fused, f16_store_flush: false };
    pub const FLUSH: FloatEnv = FloatEnv { denorm: Denorm::Flush, fma: Fma::Fused, f16_store_flush: false };
    pub fn with_fma(self, fma: Fma) -> FloatEnv { FloatEnv { fma, ..self } }

    fn daz(&self, x: f32) -> f32 {
        if self.denorm == Denorm::Flush && x.is_subnormal() { f32::copysign(0.0, x) } else { x }
    }

    /// `r` is the correctly rounded (gradual underflow) result; `exact_below_min` decides the one case
    /// where that is not enough: r = +-MIN_POSITIVE, which is tiny after rounding iff the exact value
    /// lies below MIN_POSITIVE - 2^-151 in magnitude.
    fn ftz(&self, r: f32, exact: impl FnOnce() -> (f64, f64)) -> f32 {
        if self.denorm == Denorm::Preserve { return r; }
        if r.is_subnormal() { return f32::copysign(0.0, r); }
        if r.abs() == f32::MIN_POSITIVE {
            let (hi, lo) = exact();
            let t = f32::MIN_POSITIVE as f64 - 2f64.powi(-151);
            let (ah, al) = if hi < 0.0 { (-hi, -lo) } else { (hi, lo) };
            if ah < t || (ah == t && al < 0.0) { return f32::copysign(0.0, r); }
        }
        r
    }

    pub fn fma(&self, a: f32, b: f32, c: f32) -> f32 {
        if self.fma == Fma::Split { return self.add(self.mul(a, b), c); }
        let (a, b, c) = (self.daz(a), self.daz(b), self.daz(c));
        let r = a.mul_add(b, c);
        // a*b is exact in f64 (48 bits); two_sum with c gives the exact sum as hi + lo
        self.ftz(r, || two_sum(a as f64 * b as f64, c as f64))
    }
    pub fn add(&self, a: f32, b: f32) -> f32 {
        let (a, b) = (self.daz(a), self.daz(b));
        self.ftz(a + b, || two_sum(a as f64, b as f64))
    }
    pub fn mul(&self, a: f32, b: f32) -> f32 {
        let (a, b) = (self.daz(a), self.daz(b));
        self.ftz(a * b, || (a as f64 * b as f64, 0.0))
    }
    /// f32 -> f16, RTE.
    pub fn to_f16(&self, x: f32) -> u16 {
        let h = half::f16::from_f32(x);
        let b = h.to_bits();
        if self.f16_store_flush && b & 0x7c00 == 0 && b & 0x03ff != 0 { return b & 0x8000; }
        b
    }
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

fn f16v(b: u16) -> f32 { half::f16::from_bits(b).to_f32() }

pub const ACT_NONE: u32 = 0;
pub const ACT_GELU_ERF: u32 = 1;
pub const ACT_SILU: u32 = 2;
pub const ACT_RELU: u32 = 3;
pub const ACT_GELU_TANH: u32 = 4;
pub const ACT_SIGMOID: u32 = 5;

/// Whether `act` is Exact (every activation is: the reciprocal and square-root seeds in common.glsl are
/// fma sequences, not the implementation-precision `1.0 / b` or `inversesqrt`).
pub fn act_exact(act: u32) -> Result<(), String> {
    match act {
        ACT_NONE | ACT_RELU | ACT_GELU_ERF | ACT_SILU | ACT_GELU_TANH | ACT_SIGMOID => Ok(()),
        _ => Err(format!("ACT {act} unknown")),
    }
}

/// common.glsl `act_apply`.
fn act_apply(env: &FloatEnv, act: u32, x: f32) -> Result<f32, String> {
    match act {
        ACT_NONE => Ok(x),
        // max(x, 0.0): FMax returns +0 for -0 on the devices checked (the tests decide), NaN undefined
        ACT_RELU => {
            if x.is_nan() { return Err("RELU of NaN: SPIR-V FMax result undefined".into()); }
            let x = env.daz(x);
            Ok(if x > 0.0 { x } else { 0.0 })
        }
        ACT_GELU_ERF => { let e = erf_acc(env, env.mul(x, c(0.70710678118654752440))); Ok(env.mul(env.mul(0.5, x), env.add(1.0, e))) }
        ACT_SILU => Ok(div_acc(env, x, env.add(1.0, exp_acc(env, -x)))),
        ACT_GELU_TANH => {
            let inner = env.mul(c(0.79788456080286535588), env.fma(env.mul(c(0.044715), x), env.mul(x, x), x));
            Ok(env.mul(env.mul(0.5, x), env.add(1.0, tanh_acc(env, inner))))
        }
        ACT_SIGMOID => Ok(rcp_acc(env, env.add(1.0, exp_acc(env, -x)))),
        a => Err(act_exact(a).unwrap_err()),
    }
}

// ------------------------------------------------------------------ common.glsl math, op for op

/// A GLSL float literal (an f32 constant).
fn c(x: f64) -> f32 { x as f32 }
fn special(x: f32) -> bool { x.is_nan() || x.is_infinite() }
/// GLSL frexp: m in [0.5, 1), x = m 2^e (x finite, nonzero).
fn frexp(x: f32) -> (f32, i32) {
    let (mut v, mut e) = (x as f64, 0i32);
    while v.abs() >= 1.0 { v *= 0.5; e += 1; }
    while v.abs() < 0.5 { v *= 2.0; e -= 1; }
    (v as f32, e)
}
/// GLSL ldexp: x 2^n (exact while the result is normal).
fn ldexp(x: f32, n: i32) -> f32 { (x as f64 * 2f64.powi(n)) as f32 }

fn rcp_mant(env: &FloatEnv, m: f32) -> f32 {
    let mut r = env.fma(c(-1.8823529411764706), m, c(2.8235294117647059));
    for _ in 0..3 { let e = env.fma(-m, r, 1.0); r = env.fma(r, e, r); }
    r
}
pub fn rcp_acc(env: &FloatEnv, b: f32) -> f32 {
    if b == 0.0 || special(b) { return 1.0 / b; }
    let (m, ex) = frexp(b.abs());
    let r = ldexp(rcp_mant(env, m), -ex);
    let r = if b < 0.0 { -r } else { r };
    let e = env.fma(-b, r, 1.0);
    env.fma(r, e, r)
}
pub fn div_acc(env: &FloatEnv, a: f32, b: f32) -> f32 {
    if b == 0.0 || special(b) || special(a) { return a / b; }
    let r = rcp_acc(env, b);
    let q = env.mul(a, r);
    let rem = env.fma(-b, q, a);
    env.fma(rem, r, q)
}
fn rsqrt_seed(env: &FloatEnv, x: f32) -> f32 {
    let (mut m, mut ex) = frexp(x);
    if ex & 1 != 0 { m = env.mul(0.5, m); ex += 1; }
    let mut r = env.fma(env.fma(c(1.6384663581848145), m, c(-3.2851409912109375)), m, c(2.670743465423584));
    let hm = env.mul(0.5, m);
    for _ in 0..3 { let e = env.fma(env.mul(-hm, r), r, 0.5); r = env.fma(r, e, r); }
    ldexp(r, -(ex / 2))
}
pub fn sqrt_acc(env: &FloatEnv, x: f32) -> f32 {
    if x <= 0.0 || special(x) { return if x == 0.0 { x } else if x < 0.0 { f32::NAN } else { x }; }
    let r = rsqrt_seed(env, x);
    let h = env.mul(0.5, r);
    let s = env.mul(x, r);
    let e = env.fma(-s, s, x);
    env.fma(e, h, s)
}
pub fn rsqrt_acc(env: &FloatEnv, x: f32) -> f32 {
    if x <= 0.0 || special(x) { return if x == 0.0 { f32::INFINITY } else if x < 0.0 { f32::NAN } else { 0.0 }; }
    let mut r = rsqrt_seed(env, x);
    let hx = env.mul(0.5, x);
    for _ in 0..2 { let e = env.fma(env.mul(-hx, r), r, 0.5); r = env.fma(r, e, r); }
    r
}
pub fn exp_acc(env: &FloatEnv, x: f32) -> f32 {
    if x.is_nan() { return x; }
    if x > 88.72283935546875 { return f32::INFINITY; }
    if x < -103.97283935546875 { return 0.0; }
    let n = env.mul(x, c(1.44269504088896341)).round_ties_even();
    let mut r = env.fma(n, -0.693359375, x);
    r = env.fma(n, c(2.12194440e-4), r);
    let mut p = c(1.9875691500E-4);
    for k in [1.3981999507E-3, 8.3334519073E-3, 4.1665795894E-2, 1.6666665459E-1, 5.0000001201E-1] { p = env.fma(p, r, c(k)); }
    let rr = env.mul(r, r);
    let y = env.add(env.fma(p, rr, r), 1.0);
    let ni = n as i32;
    let h = ni / 2;
    ldexp(ldexp(y, h), ni - h)
}
pub fn tanh_acc(env: &FloatEnv, x: f32) -> f32 {
    if x.is_nan() { return x; }
    let z = x.abs();
    if z > 0.625 {
        if z > 9.1 { return if x > 0.0 { 1.0 } else { -1.0 }; }
        let s = exp_acc(env, env.add(z, z));
        let r = env.add(1.0, -div_acc(env, 2.0, env.add(s, 1.0)));
        return if x < 0.0 { -r } else { r };
    }
    if z < 1e-30 { return x; }
    let s = env.mul(x, x);
    let mut p = c(-5.70498872745E-3);
    for k in [2.06390887954E-2, -5.37397155531E-2, 1.33314422036E-1, -3.33332819422E-1] { p = env.fma(p, s, c(k)); }
    env.fma(env.mul(p, s), x, x)
}
fn erfc_big(env: &FloatEnv, x: f32) -> f32 {
    if x > 10.0 { return 0.0; }
    let hi = f32::from_bits(x.to_bits() & 0xffff_f000);
    let z = env.mul(exp_acc(env, env.mul(-hi, hi)), exp_acc(env, env.mul(-env.add(x, -hi), env.add(x, hi))));
    let q = rcp_acc(env, x);
    let y = env.mul(q, q);
    let ks: &[f64] = if x < 2.0 {
        &[2.326819970068386E-2, -1.387039388740657E-1, 3.687424674597105E-1, -5.824733027278666E-1, 6.210004621745983E-1, -4.944515323274145E-1, 3.404879937665872E-1, -2.741127028184656E-1, 5.638259427386472E-1]
    } else {
        &[-1.047766399936249E+1, 1.297719955372516E+1, -7.495518717768503E+0, 2.921019019210786E+0, -1.015265279202700E+0, 4.218463358204948E-1, -2.820767439740514E-1, 5.641895067754075E-1]
    };
    let mut p = c(ks[0]);
    for &k in &ks[1..] { p = env.fma(p, y, c(k)); }
    env.mul(env.mul(z, q), p)
}
pub fn erf_acc(env: &FloatEnv, x: f32) -> f32 {
    if x.is_nan() { return x; }
    let a = x.abs();
    if a > 1.0 {
        let r = env.add(1.0, -erfc_big(env, a));
        return if x < 0.0 { -r } else { r };
    }
    let z = env.mul(x, x);
    let mut p = c(7.853861353153693E-5);
    for k in [-8.010193625184903E-4, 5.188327685732524E-3, -2.685381193529856E-2, 1.128358514861418E-1, -3.761262582423300E-1, 1.128379165726710E+0] { p = env.fma(p, z, c(k)); }
    env.mul(x, p)
}

/// common.glsl `epilogue`.
#[allow(clippy::too_many_arguments)]
fn epilogue(env: &FloatEnv, acc: f32, alpha: f32, bias: Option<f32>, res: Option<f32>, act: u32, res_first: bool) -> Result<f32, String> {
    let mut y = env.mul(acc, alpha);
    if let Some(b) = bias { y = env.add(y, b); }
    if let (Some(r), true) = (res, res_first) { y = env.add(y, r); }
    y = act_apply(env, act, y)?;
    if let (Some(r), false) = (res, res_first) { y = env.add(y, r); }
    Ok(y)
}

/// An f16 or f32 operand, as the kernel reads it (f16 as raw bits).
#[derive(Clone, Copy, Debug)]
pub enum Vals<'a> { F16(&'a [u16]), F32(&'a [f32]) }

impl Vals<'_> {
    fn at(&self, i: usize) -> f32 { match self { Vals::F16(v) => f16v(v[i]), Vals::F32(v) => v[i] } }
}

/// gemv_rows weights, row n at [n * K, (n + 1) * K).
#[derive(Clone, Copy, Debug)]
pub enum Weights<'a> {
    F16(&'a [u16]),
    F32(&'a [f32]),
    /// int8 with one f32 scale per output row.
    I8 { q: &'a [i8], scale: &'a [f32] },
}

/// gemv_rows spec constants and push constants that decide bits.
#[derive(Clone, Copy, Debug)]
pub struct GemvCfg {
    /// logical lanes (the Order)
    pub sg: u32,
    pub act: u32,
    pub res_first: bool,
    pub out_f32: bool,
    pub r: u32, pub n: u32, pub k: u32,
    pub ldx: u32, pub ldy: u32, pub ldr: u32,
    pub alpha: f32,
}

/// Y bytes as the kernel writes them: R rows of ldy elements (f16 or f32 LE); elements outside the
/// written columns are left zero.
pub fn gemv(env: &FloatEnv, c: &GemvCfg, x: Vals, w: Weights, bias: Option<&[f32]>, res: Option<Vals>) -> Result<Vec<u8>, String> {
    act_exact(c.act)?;
    let (sg, r, n, k) = (c.sg as usize, c.r as usize, c.n as usize, c.k as usize);
    if sg == 0 || !sg.is_power_of_two() { return Err(format!("SG {sg} must be a power of two")); }
    match w {
        Weights::F32(_) if k % 4 != 0 => return Err("W_F32 needs K % 4 == 0".into()),
        Weights::I8 { .. } if k % 16 != 0 => return Err("W_I8 needs K % 16 == 0".into()),
        _ => {}
    }
    let es = if c.out_f32 { 4 } else { 2 };
    let mut out = vec![0u8; (if r == 0 { 0 } else { (r - 1) * c.ldy as usize + n }) * es];
    let xv = |row: usize, kk: usize| x.at(row * c.ldx as usize + kk);
    // per lane, per row: the lane's accumulator after its chunk loop
    let mut lanes = vec![0f32; sg];
    for col in 0..n {
        for row in 0..r {
            for (l, acc) in lanes.iter_mut().enumerate() {
                let mut s = 0f32;
                match w {
                    Weights::F32(wv) => {
                        let mut ch = l;
                        while ch < k / 4 {
                            for t in 0..4 { s = env.fma(xv(row, ch * 4 + t), wv[col * k + ch * 4 + t], s); }
                            ch += sg;
                        }
                    }
                    Weights::I8 { q, .. } => {
                        let mut ch = l;
                        while ch < k / 16 {
                            for t in 0..16 { s = env.fma(xv(row, ch * 16 + t), q[col * k + ch * 16 + t] as f32, s); }
                            ch += sg;
                        }
                    }
                    Weights::F16(wv) if k % 8 == 0 => {
                        let mut ch = l;
                        while ch < k / 8 {
                            for t in 0..8 { s = env.fma(xv(row, ch * 8 + t), f16v(wv[col * k + ch * 8 + t]), s); }
                            ch += sg;
                        }
                    }
                    Weights::F16(wv) => {
                        let mut kk = l;
                        while kk < k { s = env.fma(xv(row, kk), f16v(wv[col * k + kk]), s); kk += sg; }
                    }
                }
                *acc = s;
            }
            // xor butterfly, off = SG/2 .. 1, v = v + partner (every lane at once)
            let mut off = sg / 2;
            while off > 0 {
                let prev = lanes.clone();
                for (l, v) in lanes.iter_mut().enumerate() { *v = env.add(prev[l], prev[l ^ off]); }
                off >>= 1;
            }
            // the store is done by lane r % SG
            let v = lanes[row % sg];
            let s = match w { Weights::I8 { scale, .. } => env.mul(v, scale[col]), _ => v };
            let rv = res.map(|rs| rs.at(row * c.ldr as usize + col));
            let y = epilogue(env, s, c.alpha, bias.map(|b| b[col]), rv, c.act, c.res_first)?;
            let yi = row * c.ldy as usize + col;
            if c.out_f32 { out[yi * 4..yi * 4 + 4].copy_from_slice(&y.to_le_bytes()); }
            else { out[yi * 2..yi * 2 + 2].copy_from_slice(&env.to_f16(y).to_le_bytes()); }
        }
    }
    Ok(out)
}

/// gemm_fma spec constants and push constants that decide bits.
#[derive(Clone, Copy, Debug)]
pub struct GemmCfg {
    pub parts: u32,
    pub gt: u32,
    pub act: u32,
    pub res_first: bool,
    pub out_f32: bool,
    pub batch: u32,
    pub m: u32, pub n: u32, pub k: u32,
    pub lda: u32, pub ldb: u32, pub ldc: u32, pub ldr: u32,
    pub sa: u32, pub sb: u32, pub sc: u32, pub sr: u32,
    pub alpha: f32,
}

/// C bytes for every batch: element (z, m, n) at z * sc + m * ldc + n (f16 or f32 LE); the buffer
/// spans the furthest element, unwritten elements zero.
pub fn gemm(env: &FloatEnv, c: &GemmCfg, a: Vals, b: Vals, bias: Option<&[f32]>, res: Option<Vals>) -> Result<Vec<u8>, String> {
    act_exact(c.act)?;
    if c.parts == 0 { return Err("PARTS must be >= 1".into()); }
    let (m, n, k) = (c.m as usize, c.n as usize, c.k as usize);
    let kt_n = k.div_ceil(16);
    let tpp = kt_n.div_ceil(c.parts as usize);
    let gt = c.gt as usize;
    let es = if c.out_f32 { 4 } else { 2 };
    let len = if c.batch == 0 || m == 0 || n == 0 { 0 } else {
        (c.batch as usize - 1) * c.sc as usize + (m - 1) * c.ldc as usize + n
    };
    let mut out = vec![0u8; len * es];
    for z in 0..c.batch as usize {
        for gm in 0..m {
            for gn in 0..n {
                let (mut acc, mut tot, mut mid) = (0f32, 0f32, 0f32);
                for kt in 0..kt_n {
                    let k0 = kt * 16;
                    for kk in 0..16.min(k - k0) {
                        let av = a.at(z * c.sa as usize + gm * c.lda as usize + k0 + kk);
                        let bv = b.at(z * c.sb as usize + gn * c.ldb as usize + k0 + kk);
                        acc = env.fma(av, bv, acc);
                    }
                    if gt > 0 {
                        let gfirst = kt % gt == 0;
                        let gend = (kt + 1) % gt == 0 || kt + 1 == kt_n;
                        let tfirst = kt / gt == 0;
                        mid = if gfirst { acc } else { env.add(mid, acc) };
                        acc = 0.0;
                        if gend { tot = if tfirst { mid } else { env.add(tot, mid) }; }
                    } else if c.parts > 1 && ((kt + 1) % tpp == 0 || kt + 1 == kt_n) {
                        tot = if kt / tpp == 0 { acc } else { env.add(tot, acc) };
                        acc = 0.0;
                    }
                }
                if c.parts == 1 && gt == 0 { tot = acc; }
                let rv = res.map(|r| r.at(z * c.sr as usize + gm * c.ldr as usize + gn));
                let y = epilogue(env, tot, c.alpha, bias.map(|b| b[gn]), rv, c.act, c.res_first)?;
                let ci = z * c.sc as usize + gm * c.ldc as usize + gn;
                if c.out_f32 { out[ci * 4..ci * 4 + 4].copy_from_slice(&y.to_le_bytes()); }
                else { out[ci * 2..ci * 2 + 2].copy_from_slice(&env.to_f16(y).to_le_bytes()); }
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ row kernels (norm, attention, features)

/// common.glsl `log_acc`.
pub fn log_acc(env: &FloatEnv, x: f32) -> f32 {
    if x.is_nan() || x < 0.0 { return f32::NAN; }
    if x == 0.0 { return f32::NEG_INFINITY; }
    if x.is_infinite() { return x; }
    let (mut m, mut e) = frexp(x);
    if m < c(0.70710678118654752440) { e -= 1; m = env.add(env.add(m, m), -1.0); } else { m = env.add(m, -1.0); }
    let z = env.mul(m, m);
    let mut y = c(7.0376836292E-2);
    for k in [-1.1514610310E-1, 1.1676998740E-1, -1.2420140846E-1, 1.4249322787E-1, -1.6668057665E-1, 2.0000714765E-1, -2.4999993993E-1, 3.3333331174E-1] { y = env.fma(y, m, c(k)); }
    y = env.mul(env.mul(y, m), z);
    let fe = e as f32;
    y = env.fma(fe, c(-2.12194440e-4), y);
    y = env.fma(-0.5, z, y);
    let r = env.add(m, y);
    env.fma(fe, 0.693359375, r)
}

/// TREE_SUM over `red` (len WG): element t gets t + s for s = WG/2 .. 1.
fn tree_sum(env: &FloatEnv, red: &mut [f32]) -> f32 {
    let mut s = red.len() / 2;
    while s > 0 { for t in 0..s { red[t] = env.add(red[t], red[t + s]); } s /= 2; }
    red[0]
}

/// norm.comp MODE 0 on one row (f32 in and out): WG strided partials, a tree, mean, the same for the
/// variance by fma, rsqrt, then fma(y, gamma, beta).
pub fn norm_row(env: &FloatEnv, wg: usize, x: &[f32], gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let w = x.len();
    let mut red = vec![0f32; wg];
    for (t, r) in red.iter_mut().enumerate() { let mut s = 0f32; let mut i = t; while i < w { s = env.add(s, x[i]); i += wg; } *r = s; }
    let mean = div_acc(env, tree_sum(env, &mut red), w as f32);
    for (t, r) in red.iter_mut().enumerate() { let mut v = 0f32; let mut i = t; while i < w { let d = env.add(x[i], -mean); v = env.fma(d, d, v); i += wg; } *r = v; }
    let inv = rsqrt_acc(env, env.add(div_acc(env, tree_sum(env, &mut red), w as f32), eps));
    for i in 0..w { let y = env.mul(env.add(x[i], -mean), inv); out[i] = env.fma(y, gamma[i], beta[i]); }
}

/// attn_bidir.comp for one query row (f32 q, k, v; f32 out): keys 0..len in order, KC at a time; per-key
/// online softmax, or with CHUNK_ACC per-chunk sums merged once per chunk. `k(j)`, `v(j)` give key j's row.
pub fn attn_row<'a>(env: &FloatEnv, kc: usize, chunk_acc: bool, scale: f32, q: &[f32], len: usize, k: impl Fn(usize) -> &'a [f32], v: impl Fn(usize) -> &'a [f32], out: &mut [f32]) {
    let d = q.len();
    let score = |j: usize| { let kj = k(j); let mut s = 0f32; for t in 0..d { s = env.fma(q[t], kj[t], s); } env.mul(s, scale) };
    let mut m = f32::NEG_INFINITY;
    let mut l = 0f32;
    let mut ov = vec![0f32; d];
    let mut j0 = 0;
    while j0 < len {
        let jn = kc.min(len - j0);
        if chunk_acc {
            let sc: Vec<f32> = (0..jn).map(|j| score(j0 + j)).collect();
            let cm = sc.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
            let mut cl = 0f32;
            let mut co = vec![0f32; d];
            for (j, &sj) in sc.iter().enumerate() {
                let e = exp_acc(env, env.add(sj, -cm));
                cl = env.add(cl, e);
                let vj = v(j0 + j);
                for t in 0..d { co[t] = env.fma(e, vj[t], co[t]); }
            }
            if cm > m {
                let corr = exp_acc(env, env.add(m, -cm));
                l = env.add(env.mul(l, corr), cl);
                for t in 0..d { ov[t] = env.add(env.mul(ov[t], corr), co[t]); }
                m = cm;
            } else {
                let corr = exp_acc(env, env.add(cm, -m));
                l = env.add(l, env.mul(cl, corr));
                for t in 0..d { ov[t] = env.add(ov[t], env.mul(co[t], corr)); }
            }
        } else {
            for j in j0..j0 + jn {
                let s = score(j);
                let vj = v(j);
                if s > m {
                    let corr = exp_acc(env, env.add(m, -s));
                    l = env.fma(l, corr, 1.0);
                    for t in 0..d { ov[t] = env.fma(ov[t], corr, vj[t]); }
                    m = s;
                } else {
                    let e = exp_acc(env, env.add(s, -m));
                    l = env.add(l, e);
                    for t in 0..d { ov[t] = env.fma(e, vj[t], ov[t]); }
                }
            }
        }
        j0 += jn;
    }
    for t in 0..d { out[t] = if l > 0.0 { div_acc(env, ov[t], l) } else { 0.0 }; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flush_model() {
        let e = FloatEnv::FLUSH;
        let d = f32::from_bits(1);
        assert_eq!(e.add(d, 0.0).to_bits(), 0);
        assert_eq!(e.add(-d, -0.0).to_bits(), 0x8000_0000);
        assert_eq!(FloatEnv::PRESERVE.add(d, 0.0), d);
        // 2^-70 * 2^-70 = 2^-140: denormal, flushed
        let t = 2f32.powi(-70);
        assert_eq!(e.mul(t, t), 0.0);
        assert_eq!(FloatEnv::PRESERVE.mul(t, t), f32::from_bits(1 << 9));
        // a product rounding up to MIN_POSITIVE from below 2^-126 - 2^-151 is tiny after rounding
        let a = f32::from_bits(0x3f7f_ffff); // 1 - 2^-24
        assert_eq!(e.mul(a, f32::MIN_POSITIVE), 0.0);
        assert_eq!(FloatEnv::PRESERVE.mul(a, f32::MIN_POSITIVE), f32::MIN_POSITIVE);
    }

    #[test]
    fn math_close_to_exact() {
        // the fma-seeded functions against f64: div and sqrt correctly rounded here, the rest within 2 ulp
        let e = FloatEnv::PRESERVE;
        let ulp = |x: f32| (f32::from_bits(x.abs().to_bits() + 1) - x.abs()) as f64;
        let mut s = 0x1234_5678u32;
        for _ in 0..20000 {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            let a = f32::from_bits((s & 0x007f_ffff) | 0x3f80_0000) * if s & 1 == 0 { 3.0 } else { -0.37 };
            let b = f32::from_bits(((s >> 7) & 0x007f_ffff) | 0x3f00_0000) * 1e3;
            assert_eq!(div_acc(&e, a, b), a / b, "div {a} {b}");
            assert_eq!(sqrt_acc(&e, b), b.sqrt(), "sqrt {b}");
            assert!((rsqrt_acc(&e, b) as f64 - 1.0 / (b as f64).sqrt()).abs() <= ulp(rsqrt_acc(&e, b)), "rsqrt {b}");
            assert!((exp_acc(&e, a) as f64 - (a as f64).exp()).abs() <= 2.0 * ulp(exp_acc(&e, a)), "exp {a}");
        }
        assert!(act_exact(9).is_err());
    }

    #[test]
    fn gemv_lane_order() {
        // K = 4, SG = 2, scalar path (K % 8 != 0): lane 0 sums k 0, 2; lane 1 sums k 1, 3; then add
        let big = 2f32.powi(24);
        let x = [big, 1.0, -big, 1.0];
        let w: Vec<u16> = [1.0f32; 4].iter().map(|v| half::f16::from_f32(*v).to_bits()).collect();
        let c = GemvCfg { sg: 2, act: 0, res_first: false, out_f32: true, r: 1, n: 1, k: 4, ldx: 4, ldy: 1, ldr: 0, alpha: 1.0 };
        let y = gemv(&FloatEnv::PRESERVE, &c, Vals::F32(&x), Weights::F16(&w), None, None).unwrap();
        assert_eq!(f32::from_le_bytes(y[..4].try_into().unwrap()), 2.0);
        let c1 = GemvCfg { sg: 1, ..c };
        let y1 = gemv(&FloatEnv::PRESERVE, &c1, Vals::F32(&x), Weights::F16(&w), None, None).unwrap();
        assert_eq!(f32::from_le_bytes(y1[..4].try_into().unwrap()), 1.0);
    }
}
