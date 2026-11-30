//! The tuner: run when a contract has no shipped or stored schedule on this device, from
//! `Builder::finish`, before anything is computed under the contract.
//!
//! - Rates first (once per device, stored): stream read and a small FMA GEMM, pessimised x4, so every
//!   candidate's op splits under `OP_EST_CAP_MS` at this device's speed and no submission nears 50 ms.
//! - Each candidate is realized alone in a shadow builder (the program's tensor sizes, contents
//!   undefined), calibrated (every op in its own submission; a slice over `HARD_SLICE_MS` drops the
//!   candidate) and timed best of 5.
//! - The fastest wins; candidates within 0.5% of it go to the lowest id, so a re-tune on quiet hardware
//!   picks the same. When the contract's order is already decided (another row bucket), only tilings
//!   under that order compete: rows never move an order.
//! - The winner is stored (`Schedules::learn`) and never re-tuned under the same key.
//!
//! Exactness of the candidates is the T0 tests' job (emu for Lanes orders, the oracle for the rest):
//! the tuner only measures.

use crate::plan::{Builder, Candidates, Rates, Realize};
use crate::schedule::{Choice, Key, Schedule};
use crate::vk::*;

fn time_candidate(dev: &mut Device, b: &Builder, realize: &Realize, s: &Schedule) -> Result<f64, String> {
    s.validate()?;
    let mut tb = b.shadow();
    tb.rates = dev.schedules.rates;
    realize(&mut tb, s).map_err(|e| e.to_string())?;
    let mut p = tb.finish(dev).map_err(|e| e.to_string())?;
    let r = (|| -> Result<f64, crate::Error> {
        p.calibrate(dev, crate::plan::DEFAULT_SLICE_MS)?;
        let mut best = f64::MAX;
        for _ in 0..5 { best = best.min(p.run(dev)?.gpu_s); }
        Ok(best)
    })();
    p.free(dev);
    r.map_err(|e| e.to_string())
}

fn gemm_once(dev: &mut Device, size: u32) -> Result<f64, crate::Error> {
    let (m, n, k) = (size, size, size);
    let mut b = Builder::new().aligned_for(dev);
    let a = b.tensor("a", crate::plan::Kind::Input, (m * k * 2) as u64);
    let w = b.tensor("w", crate::plan::Kind::Input, (n * k * 2) as u64);
    let c = b.tensor("c", crate::plan::Kind::Output, (m * n * 2) as u64);
    let p = GemmFmaPush { M: m, N: n, K: k, lda: k, ldb: k, ldc: n, ldr: n, sa: 0, sb: 0, sc: 0, sr: 0, alpha: 1.0 };
    crate::ops::forced::gemm(&mut b, "rates", crate::ops::GemmKernel::Fma(GemmFmaSpec::default()), p, 1, a, w, c, None, None)?;
    let mut prog = b.finish(dev)?;
    let r = (|| {
        prog.calibrate(dev, crate::plan::DEFAULT_SLICE_MS)?;
        let mut best = f64::MAX;
        for _ in 0..3 { best = best.min(prog.run(dev)?.gpu_s); }
        Ok(best)
    })();
    prog.free(dev);
    r
}

/// Measure and store this device's rates (pessimised x4).
pub fn measure_rates(dev: &mut Device) -> Result<Rates, crate::Error> {
    // stream read grown from 1 MiB the same way (lavapipe reads 16 MiB in about 50 ms)
    let mut mb = 1u64;
    let gbs = loop {
        let g = dev.probe_read(Residence::Gtt, mb << 20, 3)?;
        let ms = (mb << 20) as f64 / (g * 1e9) * 1e3;
        if mb >= 16 || ms * 2.0 > crate::plan::OP_EST_CAP_MS { break g; }
        mb *= 2;
    };
    // GEMM size grown from small: a CPU device (lavapipe) runs 256^3 in hundreds of ms, so stop once
    // the next size (8x the work) could pass the per-op cap
    let mut size = 32u32;
    let (mut best, mut m, mut n, mut k);
    loop {
        (m, n, k) = (size, size, size);
        best = gemm_once(dev, m)?;
        if size >= 256 || best * 8.0 * 1e3 > crate::plan::OP_EST_CAP_MS { break; }
        size *= 2;
    }
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64) / best.max(1e-9) / 4.0;
    let r = Rates { flops, gemm_flops: flops, blk_flops: flops, bytes_per_s: gbs * 1e9 / 4.0 };
    dev.schedules.set_rates(r)?;
    Ok(r)
}

pub(crate) fn tune(dev: &mut Device, b: &Builder, key: &Key, rows: u32, candidates: Candidates, realize: &Realize) -> Result<Schedule, String> {
    if !dev.schedules.rates_measured { measure_rates(dev).map_err(|e| format!("rates: {e}"))?; }
    let fixed = dev.schedules.order_of(key);
    let cands = candidates(dev.caps(), key, rows, fixed.as_ref());
    if cands.is_empty() { return Err(format!("no candidate schedule on this device ({:?})", dev.caps().vendor)); }
    let mut timed: Vec<(usize, f64, Schedule)> = Vec::new();
    let mut why = Vec::new();
    for (id, s) in cands.into_iter().enumerate() {
        if let Some((k, o)) = &fixed { if s.kernel != *k || s.order != *o { continue; } }
        match time_candidate(dev, b, realize, &s) {
            Ok(t) => timed.push((id, t, s)),
            Err(e) => why.push(format!("#{id}: {e}")),
        }
    }
    let best = timed.iter().map(|x| x.1).fold(f64::MAX, f64::min);
    let win = timed.into_iter().filter(|x| x.1 <= best * 1.005).min_by_key(|x| x.0)
        .ok_or_else(|| format!("every candidate failed: {}", why.join("; ")))?;
    let s = win.2;
    dev.schedules.learn(key, Choice { kernel: s.kernel, order: s.order.clone(), by_rows: vec![(rows, s.tile.clone())] }).map_err(|e| e.to_string())?;
    Ok(s)
}
