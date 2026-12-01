//! The Nemotron programs' plan, emulated on the host op for op (`spirivia_infer::emu`): every kernel's
//! own f32 operations in its own order, with the orders the device's tuning table gives its schedule.
//! T1 compares the device with this bit for bit (implementation exactness). `Plan::check` refuses a
//! program whose ops do not run the orders the emulation used (a schedule or table change).
#![allow(dead_code)]
use spirivia_infer::blob::Blob;
use spirivia_infer::emu::{self, FloatEnv, GemmCfg, Vals};
use spirivia_infer::models::nemotron::{self as nm, Precision, D, FF, HD, HEAD, HEADS, LAYERS, LMAX, MELS, NB, NFFT, SPK, SUB};
use std::collections::HashMap;

pub const TABLE: &str = "radv-1002-1114.json";

/// The orders of one plan, from the shipped tuning table, and the ops they were taken for.
pub struct Plan { pr: Precision, table: HashMap<String, (String, Vec<(u32, u32)>)>, pub used: std::cell::RefCell<Vec<(String, &'static str, Vec<(u32, u32)>)>> }

impl Plan {
    pub fn new(pr: Precision) -> Plan {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tuning").join(TABLE);
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let table = v["entries"].as_array().unwrap().iter().map(|e| {
            let order = e["order"].as_array().unwrap().iter().map(|kv| (kv[0].as_u64().unwrap() as u32, kv[1].as_u64().unwrap() as u32)).collect();
            (e["key"].as_str().unwrap().to_string(), (e["kernel"].as_str().unwrap().to_string(), order))
        }).collect();
        Plan { pr, table, used: Default::default() }
    }
    fn order(&self, label: &str, key: String, kernel: &'static str) -> Vec<(u32, u32)> {
        let (k, o) = self.table.get(&key).unwrap_or_else(|| panic!("{TABLE} has no entry {key} ({label})"));
        assert_eq!(k, kernel, "{TABLE} {key}: kernel {k}, the emulation models {kernel}");
        self.used.borrow_mut().push((label.to_string(), kernel, o.clone()));
        o.clone()
    }
    fn gemm_order(&self, label: &str, act: u32, bias: bool, res: bool, n: u32, k: u32) -> (u32, u32) {
        let acc = match self.pr { Precision::F32Fma => 0, Precision::F32FmaTiled => 1, Precision::F32Split => panic!("the split plan is not emulated") };
        let key = format!("gemm|0={act},1={},2={},3=0,4=1,5=1,6=1,7=1,8=0,9=0,10=0,11=0,12={acc}|{n},{k},1", bias as u32, res as u32);
        let o = self.order(label, key, "gemm_fma");
        let get = |id: u32| o.iter().find(|e| e.0 == id).map(|e| e.1);
        (get(2).unwrap_or(1), get(11).unwrap_or(0))
    }
    /// Every op the emulation took an order for runs that order in `prog` (its spec entries hold it).
    pub fn check(&self, prog: &spirivia_infer::plan::Program) {
        let specs = prog.op_specs();
        for (label, kernel, order) in self.used.borrow().iter() {
            let ops: Vec<_> = specs.iter().filter(|(l, _, _)| l == label || l.starts_with(&format!("{label}."))).collect();
            assert!(!ops.is_empty(), "no op {label} in the program");
            for (l, k, e) in ops {
                assert_eq!(k, kernel, "{l}: kernel {k}, the emulation models {kernel}");
                for kv in order { assert!(e.contains(kv), "{l}: spec {e:?} lacks the emulated order {kv:?} ({TABLE}): the schedule changed"); }
            }
        }
    }
}

pub struct W<'a> { b: &'a Blob }
impl W<'_> {
    pub fn new(b: &Blob) -> W<'_> { W { b } }
    pub fn f(&self, n: &str) -> Vec<f32> { self.b.bytes(n).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
}

fn env() -> FloatEnv { FloatEnv::PRESERVE }
const THREADS: usize = 4;

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }

/// gemm_fma on [m, k] x [n, k]^T, f32 out, rows split over threads (a row's bits do not depend on M).
#[allow(clippy::too_many_arguments)]
fn gemm(plan: &Plan, label: &str, a: &[f32], m: usize, k: usize, w: &[f32], n: usize, bias: Option<&[f32]>, res: Option<&[f32]>, act: u32) -> Vec<f32> {
    let (parts, gt) = plan.gemm_order(label, act, bias.is_some(), res.is_some(), n as u32, k as u32);
    let per = m.div_ceil(THREADS).max(1);
    let mut out = vec![0f32; m * n];
    std::thread::scope(|s| {
        for (i, o) in out.chunks_mut(per * n).enumerate() {
            let r0 = i * per;
            let rows = o.len() / n;
            s.spawn(move || {
                let cfg = GemmCfg { parts, gt, act, res_first: false, out_f32: true, batch: 1, m: rows as u32, n: n as u32, k: k as u32,
                    lda: k as u32, ldb: k as u32, ldc: n as u32, ldr: n as u32, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 };
                let r = res.map(|r| Vals::F32(&r[r0 * n..(r0 + rows) * n]));
                let y = emu::gemm(&env(), &cfg, Vals::F32(&a[r0 * k..(r0 + rows) * k]), Vals::F32(w), bias, r).unwrap();
                o.copy_from_slice(&f32s(&y));
            });
        }
    });
    out
}

fn norm(plan: &Plan, label: &str, x: &[f32], rows: usize, g: &[f32], b: &[f32]) -> Vec<f32> {
    let o = plan.order(label, format!("norm|1=0,2=1,3=1|{D}"), "norm");
    let wg = o.iter().find(|e| e.0 == 0).map(|e| e.1).unwrap_or(256) as usize;
    let d = D as usize;
    let mut out = vec![0f32; rows * d];
    for r in 0..rows { emu::norm_row(&env(), wg, &x[r * d..(r + 1) * d], g, b, nm::EPS, &mut out[r * d..(r + 1) * d]); }
    out
}

/// eltwise OP 32 (rotate_half), positions = row index.
fn rope(x: &[f32], rows: usize, tab: &[f32]) -> Vec<f32> {
    let e = env();
    let (d, hd, h) = (D as usize, HD as usize, HD as usize / 2);
    let mut o = vec![0f32; rows * d];
    for r in 0..rows {
        for c in 0..d {
            let dd = c % hd;
            let j = dd % h;
            let (cs, sn) = (tab[r * hd + j], tab[r * hd + h + j]);
            let g = r * d + c;
            let other = if dd < h { -x[g + h] } else { x[g - h] };
            o[g] = e.add(e.mul(x[g], cs), e.mul(other, sn));
        }
    }
    o
}

fn attn(plan: &Plan, label: &str, q: &[f32], k: &[f32], v: &[f32], rows: usize, keys: usize) -> Vec<f32> {
    let o = plan.order(label, format!("attn_bidir|1={HD},3=1,4=1,5=1|{LMAX}"), "attn_bidir");
    let get = |id: u32, dflt: u32| o.iter().find(|e| e.0 == id).map(|e| e.1).unwrap_or(dflt);
    let (kc, ca) = (get(2, 32) as usize, get(6, 0) == 1);
    let (d, hd) = (D as usize, HD as usize);
    let mut out = vec![0f32; rows * d];
    let per = rows.div_ceil(THREADS).max(1);
    std::thread::scope(|s| {
        for (i, oc) in out.chunks_mut(per * d).enumerate() {
            s.spawn(move || {
                for (ri, orow) in oc.chunks_mut(d).enumerate() {
                    let r = i * per + ri;
                    for h in 0..HEADS as usize {
                        let o0 = h * hd;
                        emu::attn_row(&env(), kc, ca, 0.125, &q[r * d + o0..r * d + o0 + hd], keys,
                            |j| &k[j * d + o0..j * d + o0 + hd], |j| &v[j * d + o0..j * d + o0 + hd], &mut orow[o0..o0 + hd]);
                    }
                }
            });
        }
    });
    out
}

/// The encoder program on one chunk input `x` [rows, 512] with `keys` valid keys: every tap the test
/// reads (in_ln, layer{i}, final, proj, up, logits), rows-valid prefix only.
pub fn encoder(plan: &Plan, w: &W, x: &[f32], rows: usize, keys: usize) -> HashMap<String, Vec<f32>> {
    let mut t = HashMap::new();
    let tab = nm::rope_table();
    let mut h = norm(plan, "in.ln", x, rows, &w.f("in.g"), &w.f("in.b"));
    t.insert("in_ln".to_string(), h.clone());
    let (d, ff) = (D as usize, FF as usize);
    for i in 0..LAYERS {
        let p = |s: &str| format!("L{i}.{s}");
        let xa = norm(plan, &p("ln1"), &h, rows, &w.f(&p("ln1.g")), &w.f(&p("ln1.b")));
        let q = rope(&gemm(plan, &p("q.gemm"), &xa, rows, d, &w.f(&p("q.wf")), d, None, None, 0), rows, &tab);
        let k = rope(&gemm(plan, &p("k.gemm"), &xa, rows, d, &w.f(&p("k.wf")), d, None, None, 0), rows, &tab);
        let v = gemm(plan, &p("v.gemm"), &xa, rows, d, &w.f(&p("v.wf")), d, None, None, 0);
        let ao = attn(plan, &p("attn"), &q, &k, &v, rows, keys);
        let hm = gemm(plan, &p("o.gemm"), &ao, rows, d, &w.f(&p("o.wf")), d, Some(&w.f(&p("o.b"))), Some(&h), 0);
        let xf = norm(plan, &p("ln2"), &hm, rows, &w.f(&p("ln2.g")), &w.f(&p("ln2.b")));
        let f1 = gemm(plan, &p("fc1.gemm"), &xf, rows, d, &w.f(&p("fc1.wf")), ff, Some(&w.f(&p("fc1.b"))), None, 1);
        h = gemm(plan, &p("fc2.gemm"), &f1, rows, ff, &w.f(&p("fc2.wf")), d, Some(&w.f(&p("fc2.b"))), Some(&hm), 0);
        t.insert(format!("layer{i}"), h.clone());
    }
    let fin = norm(plan, "fin.ln", &h, rows, &w.f("fin.g"), &w.f("fin.b"));
    t.insert("final".into(), fin.clone());
    let hd = HEAD as usize;
    let pj = gemm(plan, "proj.gemm", &fin, rows, d, &w.f("proj.wf"), hd, Some(&w.f("proj.b")), None, 0);
    t.insert("proj".into(), pj.clone());
    // proj.mask (rows past the input are +0.0) and up.im2col (k = 3, pad 1): copies
    let mut col = vec![0f32; rows * hd * 3];
    for r in 0..rows {
        for ci in 0..hd {
            for kk in 0..3 {
                let ts = r as i64 - 1 + kk as i64;
                col[r * hd * 3 + ci * 3 + kk] = if ts >= 0 && (ts as usize) < rows { pj[ts as usize * hd + ci] } else { 0.0 };
            }
        }
    }
    let up = gemm(plan, "up.gemm", &col, rows, hd * 3, &w.f("up.wf"), hd * SUB as usize, Some(&w.f("up.b")), None, 3);
    t.insert("up".into(), up.clone());
    let r8 = rows * SUB as usize;
    let dn = gemm(plan, "dense.gemm", &up, r8, hd, &w.f("dense.wf"), hd, Some(&w.f("dense.b")), None, 3);
    let lg = gemm(plan, "out.gemm", &dn, r8, hd, &w.f("out.wf"), SPK, Some(&w.f("out.b")), None, 0);
    t.insert("logits".into(), lg);
    t
}

/// The embed program on `samples` (EMB_SAMPLES, preemphasised and padded as the test writes them) with
/// `valid` mel frames: features [EMB_MEL, 128] and embeds [EMB_ROWS, 512].
pub fn embed(plan: &Plan, w: &W, samples: &[f32], valid: usize) -> (Vec<f32>, Vec<f32>) {
    let e = env();
    let (f, n, nb, mels) = (nm::EMB_MEL as usize, NFFT as usize, NB as usize, MELS as usize);
    let win = w.f("window");
    // features MODE 0: x * scale (1.0), then * window over L = NFFT
    let mut fr = vec![0f32; f * n];
    for fi in 0..f { for i in 0..n { fr[fi * n + i] = e.mul(e.mul(samples[fi * nm::HOP as usize + i], 1.0), win[i]); } }
    let spec = gemm(plan, "dft", &fr, f, n, &w.f("dft.wf"), 2 * nb, None, None, 0);
    let mut pw = vec![0f32; f * nb];
    for fi in 0..f { for b in 0..nb { let (re, im) = (spec[fi * 2 * nb + b], spec[fi * 2 * nb + nb + b]); pw[fi * nb + b] = e.fma(re, re, e.mul(im, im)); } }
    let ml = gemm(plan, "melfb", &pw, f, nb, &w.f("mel.wf"), mels, None, None, 0);
    let mut feat = vec![0f32; f * mels];
    for (r, row) in feat.chunks_mut(mels).enumerate() {
        if r >= valid { continue; }
        for c in 0..mels {
            let v = e.add(ml[r * mels + c], nm::LOG_GUARD);
            row[c] = e.mul(emu::log_acc(&e, if v > 0.0 { v } else { 0.0 }), 1.0);
        }
    }
    let emb = gemm(plan, "embed", &feat, nm::EMB_ROWS as usize, SUB as usize * mels, &w.f("emb.wf"), D as usize, None, None, 0);
    (feat, emb)
}
