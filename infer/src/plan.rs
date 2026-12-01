//! Static programs: a model's forward pass for one shape bucket, planned once and recorded once.
//! No graph interpreter at run time, no allocator, no per-node dispatch decisions.
//!
//! A `Builder` collects tensors and ops (through the typed constructors in `ops`, which are the kernel
//! manifest: they compute push constants and grids and check every byte range). `finish` then
//! - lays intermediates into one arena by lifetime, largest first, 256-byte aligned;
//! - inserts a barrier only where an op touches bytes written (or, for a write, read) since the last
//!   barrier, as byte ranges (arena tensors alias, so ranges and not tensors are the unit);
//! - creates the pipelines and records the program.
//!
//! GPU time per submission is bounded (GPU SAFETY: the 860M also drives the display; a long single
//! submission tripped a ring timeout). Every op carries an a-priori cost estimate at deliberately
//! pessimistic device rates; an op estimated above `OP_EST_CAP_MS` is refused at build time (`ops`
//! splits large GEMMs by rows, which changes no row's bits). `calibrate` then runs every op in its own
//! submission, reads the timestamps, and packs consecutive ops into slices of at most `slice_ms` of
//! measured GPU time. A measured slice above the device's `Ceiling` (`HARD_SLICE_MS` on a device that
//! can drive a display, none on a CPU device) is refused: no further submission follows it. On this
//! shared APU a slice calibrated at 4 ms can read 57 ms when another context preempts the queue, so the
//! refusal is contention, not the plan: `run` pauses and resumes after the refused slice (its work did
//! complete) with the remaining ops re-split at half the slice budget, each refusal halving again;
//! `calibrate` re-measures from the start. Both give up with `Error::SliceBudget` after
//! `MAX_OVERRUNS` refusals, so a job under persistent contention still ends with a clear error.

use crate::Error;
use crate::vk::{BufRef, Buffer, Device, Kernel, Pipeline, PushT, Recording, Residence, SpecT, Step};

/// Hard ceiling on one submission's GPU time on a device that can drive a display (Guilherme's GPU
/// safety rule): `caps::Ceiling::DISPLAY`. `Caps::ceiling` says whether a device has it.
pub const HARD_SLICE_MS: f64 = 50.0;
/// Default slice budget: one 60 Hz frame. No compositor frame-pacing probe can run headless here, so
/// this is a stated choice (ESTIMATED), not a measurement; it is a parameter of `calibrate`.
pub const DEFAULT_SLICE_MS: f64 = 16.0;
/// Refused submissions (measured over the ceiling) one `run` or `calibrate` absorbs before it fails.
pub const MAX_OVERRUNS: usize = 4;
/// Pause after a refused submission before the next one, so a transient preemption can clear.
pub const OVERRUN_PAUSE_MS: u64 = 50;
/// Pre-flight refusal threshold for one op's estimated time at the pessimistic rates below (ops split
/// themselves at half of it). 25 ms let single wav2vec2 ops MEASURE 12-17 ms, and on the shared GPU a
/// packed slice then read up to 56 ms; 12 ms keeps every op near 6 ms.
pub const OP_EST_CAP_MS: f64 = 12.0;
/// Pessimistic rates for the estimate. MEASURED on the 860M (bench 2026-11-28): K1/K2 GEMMs 150-450
/// GFLOP/s, K3 GEMV 50-160 GFLOP/s, stream read 52-75 GB/s. The first value here (0.4e12) was not
/// pessimistic: a K3 logits GEMV estimated at 22 ms took 50.4 ms. 50 GFLOP/s is below every
/// measured rate of a kernel big enough to matter.
pub const EST_FLOPS: f64 = 0.05e12;
/// K1/K2 at encoder shapes measured 150-450 GFLOP/s: their pre-flight rate.
pub const EST_GEMM_FLOPS: f64 = 0.1e12;
pub const EST_BYTES_PER_S: f64 = 15e9;
/// The blocked K1 variant measured 384-2470 GFLOP/s at every shape the core benched (bench3-5, under
/// contention included), and Whisper's encoder 0.85-1.45 TFLOP/s per op: 300 GFLOP/s stays below all
/// of them. At the generic 100 GFLOP/s its encoder GEMMs were cut into 96-row dispatches that left
/// most of the GPU idle (fc2: 850 GFLOP/s against 1.4 TFLOP/s for fc1).
pub const EST_BLK_FLOPS: f64 = 0.3e12;

pub type T = u32;

/// Pessimistic device rates for the pre-flight estimate (ops split under `OP_EST_CAP_MS` at these). The
/// 860M's shipped rates are the constants above (so its splits are today's); another device's are
/// measured by the tuner and pessimised.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates { pub flops: f64, pub gemm_flops: f64, pub blk_flops: f64, pub bytes_per_s: f64 }

impl Rates {
    pub const RADV_860M: Rates = Rates { flops: EST_FLOPS, gemm_flops: EST_GEMM_FLOPS, blk_flops: EST_BLK_FLOPS, bytes_per_s: EST_BYTES_PER_S };
    pub fn est(&self, flops: f64, bytes: f64) -> f64 { flops / self.flops + bytes / self.bytes_per_s }
    pub fn est_gemm(&self, flops: f64, bytes: f64) -> f64 { flops / self.gemm_flops + bytes / self.bytes_per_s }
}
impl Default for Rates { fn default() -> Rates { Rates::RADV_860M } }

/// A shape bucket: the static shape a program is recorded for. Rows beyond the live ones are padding
/// written as +0.0 and masked, so a row's bits do not depend on which bucket ran it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Bucket { pub rows: u32, pub len: u32 }

/// The smallest bucket that holds `need` rows, among those whose arena fits `free_bytes`; else the
/// largest that fits (the caller then runs several batches). Bits do not depend on the bucket.
pub fn pick_bucket(buckets: &[Bucket], need_rows: u32, arena_bytes: impl Fn(Bucket) -> u64, free_bytes: u64) -> Option<Bucket> {
    let mut fit: Vec<Bucket> = buckets.iter().copied().filter(|b| arena_bytes(*b) <= free_bytes).collect();
    fit.sort();
    fit.iter().copied().find(|b| b.rows >= need_rows).or_else(|| fit.last().copied())
}

/// MemAvailable from /proc/meminfo, bytes (sizing from measured headroom, design 4.5).
pub fn mem_available() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = l.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Weights: GTT (or the carve-out when the residence probe measured it faster and it fits).
    Weight,
    /// KV caches and other state kept across runs: GTT.
    Cache,
    /// Per-run inputs and params written by the host before submit: mapped upload memory.
    Input,
    /// Lives only inside the program: the arena.
    Intermediate,
    /// Read by the host after the run: host-cached readback memory.
    Output,
}

pub fn residence(k: Kind) -> Residence {
    match k {
        Kind::Weight | Kind::Cache | Kind::Intermediate => Residence::Gtt,
        Kind::Input => Residence::Upload,
        Kind::Output => Residence::Readback,
    }
}

#[derive(Clone)]
struct TensorDef { name: String, kind: Kind, bytes: u64, external: Option<BufRef>, residence: Option<Residence>, view: Option<(T, u64)> }

/// One binding of an op: a byte range of a tensor and how the kernel uses it.
#[derive(Clone, Copy, Debug)]
pub struct Bind { pub binding: u32, pub t: T, pub off: u64, pub len: u64, pub read: bool, pub write: bool }

impl Bind {
    pub fn r(binding: u32, t: T) -> Bind { Bind { binding, t, off: 0, len: 0, read: true, write: false } }
    pub fn w(binding: u32, t: T) -> Bind { Bind { binding, t, off: 0, len: 0, read: false, write: true } }
    pub fn rw(binding: u32, t: T) -> Bind { Bind { binding, t, off: 0, len: 0, read: true, write: true } }
    /// Restrict to bytes [off, off + len) of the tensor (len 0: to the end).
    pub fn at(mut self, off: u64, len: u64) -> Bind { self.off = off; self.len = len; self }
}

#[derive(Clone)]
pub struct OpDef {
    pub kernel: Kernel,
    pub entries: Vec<(u32, u32)>,
    pub subgroup: Option<u32>,
    pub push: Vec<u8>,
    pub groups: [u32; 3],
    pub binds: Vec<Bind>,
    pub est_s: f64,
    pub label: String,
}

#[derive(Default)]
pub struct Builder {
    tensors: Vec<TensorDef>,
    ops: Vec<OpDef>,
    /// Rates the `ops` constructors estimate with (the device's, from `for_device`).
    pub rates: Rates,
    /// Storage-buffer offset alignment the `ops` constructors split for (the device's
    /// minStorageBufferOffsetAlignment, from `for_device`; `new` keeps the 860M's 4). `finish` refuses a
    /// program whose offsets the device cannot bind.
    pub storage_align: u64,
    /// Contract-level ops, realized in `finish` once their schedules are resolved (tuned if missing).
    deferred: Vec<Deferred>,
    /// Tuner builders allocate only tensors some op binds.
    prune_unbound: bool,
    /// Test-only mutation control for T7: record no barriers, so synchronization validation must fire.
    pub omit_barriers_for_test: bool,
    /// Test hook (T0 and variant tests): rewrites the tiling resolved for a contract-level op. It may not
    /// move the kernel or the order, so a retiled program computes the same bits.
    pub retile: Option<Retile>,
}

/// See `Builder::retile`: (key, rows, the resolved schedule) -> a different tiling, or None to keep it.
pub type Retile = std::rc::Rc<dyn Fn(&crate::schedule::Key, u32, &crate::schedule::Schedule) -> Option<crate::schedule::Schedule>>;

/// Realizes one contract-level op under a schedule (it calls the spec-level `ops::forced` constructor).
pub type Realize = std::rc::Rc<dyn Fn(&mut Builder, &crate::schedule::Schedule) -> Result<(), Error>>;
/// Candidate schedules of a contract on a device; `order` fixed: only tilings under it.
pub type Candidates = fn(&crate::caps::Caps, &crate::schedule::Key, u32, Option<&(Kernel, Vec<(u32, u32)>)>) -> Vec<crate::schedule::Schedule>;

struct Deferred { at: usize, key: crate::schedule::Key, rows: u32, label: String, realize: Realize, candidates: Candidates }

impl Builder {
    pub fn new() -> Builder { Builder { storage_align: 4, ..Builder::default() } }

    /// A builder estimating with this device's rates and splitting at its storage-offset alignment
    /// (models use this; `new` keeps the 860M's).
    pub fn for_device(dev: &Device) -> Builder { Builder { rates: dev.schedules.rates, storage_align: dev.caps().storage_align, ..Builder::default() } }

    /// This builder splitting at `dev`'s storage-offset alignment, its rates kept (tests, probes and
    /// rate measurements built on the 860M's estimate rates).
    pub fn aligned_for(mut self, dev: &Device) -> Builder { self.storage_align = dev.caps().storage_align; self }

    /// The unit of a split along one dimension: the smallest number of its steps after which every
    /// binding offset the split moves is again a multiple of the storage alignment. `strides` are the
    /// bytes each moved offset advances per step (0: an offset the dimension does not move).
    pub fn split_unit(&self, strides: &[u64]) -> u64 {
        let a = self.storage_align.max(4);
        strides.iter().fold(1, |u, &st| lcm(u, a / gcd(a, st)))
    }

    /// A split's chunk (`chunk` of `total` steps per part, already a multiple of `unit`) rounded down to
    /// whole units of `unit` and of the alignment unit of `strides`, never below one of them. A chunk
    /// that does not split (`chunk >= total`) is kept: there is only the part at offset 0.
    pub fn aligned_chunk(&self, chunk: u64, total: u64, unit: u64, strides: &[u64]) -> u64 {
        if chunk >= total { return chunk; }
        let u = lcm(unit.max(1), self.split_unit(strides));
        (chunk / u * u).max(u)
    }

    /// Add a contract-level op: `realize` runs in `finish` under the schedule this device resolves for
    /// (`key`, `rows`). The op keeps its place in program order.
    pub fn scheduled(&mut self, label: &str, key: crate::schedule::Key, rows: u32, candidates: Candidates, realize: Realize) {
        self.deferred.push(Deferred { at: self.ops.len(), key, rows, label: label.into(), realize, candidates });
    }

    /// Resolve every deferred op (shipped table, stored record, else tune now) and splice its ops in.
    fn realize_deferred(&mut self, dev: &mut Device) -> Result<(), Error> {
        if self.deferred.is_empty() { return Ok(()); }
        let deferred = std::mem::take(&mut self.deferred);
        let orig = std::mem::take(&mut self.ops);
        let mut out = Vec::with_capacity(orig.len() + deferred.len());
        let mut cursor = 0usize;
        for d in deferred {
            out.extend(orig[cursor..d.at].iter().cloned());
            cursor = d.at;
            let sched = match dev.schedules.get(&d.key, d.rows) {
                Some((s, _)) => s,
                None => crate::tune::tune(dev, self, &d.key, d.rows, d.candidates, &d.realize).map_err(|e| Error::Plan(format!("{}: tuning {}: {e}", d.label, d.key.0)))?,
            };
            let sched = match self.retile.as_ref().and_then(|f| f(&d.key, d.rows, &sched)) {
                Some(t) if t.kernel != sched.kernel || t.order != sched.order => return Err(Error::Plan(format!("{}: retile moved the order of {}", d.label, d.key.0))),
                Some(t) => t,
                None => sched,
            };
            sched.validate().map_err(Error::Plan)?;
            (d.realize)(self, &sched)?;
            out.append(&mut self.ops);
        }
        out.extend(orig[cursor..].iter().cloned());
        self.ops = out;
        Ok(())
    }

    /// A tuner builder: the same tensors (externals become owned, contents undefined), no ops, and
    /// only tensors an op binds are allocated. Intermediates become inputs: the earlier ops that write
    /// them in the real program are not in the shadow, so the lifetime check would refuse them.
    pub(crate) fn shadow(&self) -> Builder {
        let tensors = self.tensors.iter().map(|t| TensorDef { external: None, kind: if matches!(t.kind, Kind::Weight | Kind::Intermediate) || t.external.is_some() { Kind::Input } else { t.kind }, ..t.clone() }).collect();
        Builder { tensors, rates: self.rates, storage_align: self.storage_align, prune_unbound: true, ..Builder::default() }
    }

    pub fn tensor(&mut self, name: &str, kind: Kind, bytes: u64) -> T {
        self.tensors.push(TensorDef { name: name.into(), kind, bytes: bytes.max(4), external: None, residence: None, view: None });
        (self.tensors.len() - 1) as T
    }

    /// A weight tensor placed in a chosen residence (the carve-out for a measured-hot set).
    pub fn tensor_in(&mut self, name: &str, kind: Kind, bytes: u64, residence: Residence) -> T {
        let t = self.tensor(name, kind, bytes);
        self.tensors[t as usize].residence = Some(residence);
        t
    }

    /// A buffer owned elsewhere (weights shared between the programs of several buckets).
    pub fn external(&mut self, name: &str, kind: Kind, buf: BufRef) -> T {
        self.tensors.push(TensorDef { name: name.into(), kind, bytes: buf.bytes, external: Some(buf), residence: None, view: None });
        (self.tensors.len() - 1) as T
    }

    /// A view: bytes [off, off + bytes) of another tensor (a window's slice of a batch, a cache slot, one
    /// head group of a fused projection). It aliases its root: the arena places the root, lifetimes and
    /// barriers are those of the root's byte ranges, and host reads and writes go to the root.
    pub fn view(&mut self, name: &str, parent: T, off: u64, bytes: u64) -> Result<T, Error> {
        let (root, base) = self.root(parent);
        let pb = self.tensors[parent as usize].bytes;
        if off % 4 != 0 || off + bytes > pb || bytes == 0 {
            return Err(Error::Plan(format!("view {name}: {off}+{bytes} outside {} ({pb} bytes)", self.tensors[parent as usize].name)));
        }
        let kind = self.tensors[root as usize].kind;
        self.tensors.push(TensorDef { name: name.into(), kind, bytes, external: None, residence: None, view: Some((root, base + off)) });
        Ok((self.tensors.len() - 1) as T)
    }

    /// The root tensor of a view chain and the view's byte offset in it.
    pub fn root(&self, t: T) -> (T, u64) {
        match self.tensors[t as usize].view { Some((r, o)) => (r, o), None => (t, 0) }
    }

    pub fn bytes(&self, t: T) -> u64 { self.tensors[t as usize].bytes }
    pub fn name(&self, t: T) -> &str { &self.tensors[t as usize].name }

    /// Add an op. The spec and push types must belong to the same kernel; every binding must exist in
    /// the kernel and its byte range must lie inside its tensor; the grid must be within device limits;
    /// the estimated time must be under the pre-flight cap.
    pub fn op<S: SpecT, P: PushT>(&mut self, label: &str, spec: &S, push: &P, groups: [u32; 3], binds: &[Bind], est_s: f64) -> Result<(), Error> {
        if S::KERNEL != P::KERNEL { return Err(Error::Plan(format!("{label}: spec for {:?}, push for {:?}", S::KERNEL, P::KERNEL))); }
        let k = S::KERNEL;
        if groups.iter().any(|&g| g == 0 || g > 65535) { return Err(Error::Plan(format!("{label}: grid {groups:?} outside 1..=65535"))); }
        for b in binds {
            if b.binding >= k.bindings() { return Err(Error::Plan(format!("{label}: {k:?} has no binding {}", b.binding))); }
            let tb = self.tensors.get(b.t as usize).ok_or_else(|| Error::Plan(format!("{label}: no tensor {}", b.t)))?.bytes;
            let len = if b.len == 0 { tb.saturating_sub(b.off) } else { b.len };
            if b.off % 4 != 0 || b.off + len > tb || len == 0 {
                return Err(Error::Plan(format!("{label}: binding {} range {}+{} outside tensor {} ({} bytes)", b.binding, b.off, len, self.name(b.t), tb)));
            }
            let abs = self.root(b.t).1 + b.off;
            if abs % self.storage_align.max(4) != 0 {
                return Err(Error::Plan(format!("{label}: binding {} at byte {abs} of {} is not a multiple of the storage-offset alignment {}", b.binding, self.name(b.t), self.storage_align)));
            }
        }
        let mut seen = vec![false; k.bindings() as usize];
        for b in binds {
            if seen[b.binding as usize] { return Err(Error::Plan(format!("{label}: binding {} bound twice", b.binding))); }
            seen[b.binding as usize] = true;
        }
        if est_s * 1e3 > OP_EST_CAP_MS {
            return Err(Error::SliceBudget(format!("{label}: estimated {:.1} ms at pessimistic rates exceeds the {OP_EST_CAP_MS} ms pre-flight cap; split it", est_s * 1e3)));
        }
        self.ops.push(OpDef { kernel: k, entries: spec.entries(), subgroup: spec.subgroup(), push: push.bytes(), groups, binds: binds.to_vec(), est_s, label: label.into() });
        Ok(())
    }

    pub fn ops(&self) -> &[OpDef] { &self.ops }

    /// T6 op identity: with `SPIRIVIA_DUMP_OPS=<file>` set, `finish` appends one line per op (label,
    /// kernel, SPIR-V hash, spec entries, required and read-back subgroup, ISA hash, push bytes, grid,
    /// bindings as tensor name, kind, size, offset, length, access, and the estimate) after a `P` line
    /// per program. Two builds whose dumps agree record the same programs, so they produce the same bits.
    fn dump_ops(&self, path: &std::path::Path, pipes: &[Pipeline]) -> Result<(), Error> {
        use std::fmt::Write as _;
        let hex = |b: &[u8]| b.iter().fold(String::new(), |mut s, x| { let _ = write!(s, "{x:02x}"); s });
        let mut out = format!("P {}\n", self.ops.len());
        for (op, p) in self.ops.iter().zip(pipes) {
            let binds: Vec<String> = op.binds.iter().map(|b| {
                let t = &self.tensors[b.t as usize];
                format!("{}:{}:{:?}:{}:{}:{}:{}{}", b.binding, t.name, t.kind, t.bytes, b.off, b.len, if b.read { "r" } else { "" }, if b.write { "w" } else { "" })
            }).collect();
            let _ = writeln!(out, "O {}|{}|{}|{:?}|{:?}|{}|{}|{}|{:?}|{}|{:016x}", op.label, op.kernel.name(), hex(&p.spirv_hash), op.entries, op.subgroup,
                p.subgroup, hex(&p.binary_hash), hex(&op.push), op.groups, binds.join(","), op.est_s.to_bits());
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        std::io::Write::write_all(&mut f, out.as_bytes())?;
        Ok(())
    }

    /// Lay out, check, create pipelines, record (one op per slice until `calibrate`).
    pub fn finish(mut self, dev: &mut Device) -> Result<Program, Error> {
        self.realize_deferred(dev)?;
        let n_ops = self.ops.len();
        // lifetimes of intermediates
        let mut first = vec![usize::MAX; self.tensors.len()];
        let mut last = vec![0usize; self.tensors.len()];
        for (i, op) in self.ops.iter().enumerate() {
            for b in &op.binds {
                let t = self.tensors[b.t as usize].view.map(|v| v.0).unwrap_or(b.t) as usize;
                first[t] = first[t].min(i);
                last[t] = last[t].max(i);
                if self.tensors[t].kind == Kind::Intermediate && first[t] == i && b.read && !b.write {
                    return Err(Error::Plan(format!("{}: intermediate {} read before any write", op.label, self.tensors[t].name)));
                }
            }
        }
        // arena: largest first, lowest offset free over the tensor's lifetime
        let mut order: Vec<usize> = (0..self.tensors.len()).filter(|&t| self.tensors[t].kind == Kind::Intermediate && first[t] != usize::MAX).collect();
        order.sort_by(|a, b| self.tensors[*b].bytes.cmp(&self.tensors[*a].bytes).then(a.cmp(b)));
        let mut placed: Vec<(usize, u64, u64)> = Vec::new(); // (tensor, offset, end)
        let mut offsets = vec![0u64; self.tensors.len()];
        let mut arena_bytes = 0u64;
        for &t in &order {
            let size = self.tensors[t].bytes.div_ceil(256) * 256;
            let mut clash: Vec<(u64, u64)> = placed.iter().filter(|(u, _, _)| first[*u] <= last[t] && first[t] <= last[*u]).map(|(_, o, e)| (*o, *e)).collect();
            clash.sort();
            let mut off = 0u64;
            for (o, e) in clash { if off + size <= o { break; } off = off.max(e); }
            offsets[t] = off;
            placed.push((t, off, off + size));
            arena_bytes = arena_bytes.max(off + size);
        }
        let mut owned: Vec<Buffer> = Vec::new();
        let mut refs: Vec<Option<(BufRef, u64)>> = vec![None; self.tensors.len()];
        let arena = if arena_bytes > 0 { Some(dev.alloc(Residence::Gtt, arena_bytes)?) } else { None };
        for (t, def) in self.tensors.iter().enumerate() {
            if def.view.is_some() { continue; }
            if self.prune_unbound && def.kind != Kind::Intermediate && first[t] == usize::MAX { continue; }
            if let Some(e) = def.external { refs[t] = Some((e, 0)); continue; }
            if def.kind == Kind::Intermediate {
                if let Some(a) = &arena { refs[t] = Some((Device::handle(a), offsets[t])); }
                continue;
            }
            let res = def.residence.unwrap_or(residence(def.kind));
            let b = dev.alloc(res, def.bytes)?;
            refs[t] = Some((Device::handle(&b), 0));
            owned.push(b);
        }
        for t in 0..self.tensors.len() {
            if let Some((r, o)) = self.tensors[t].view { refs[t] = refs[r as usize].map(|(b, base)| (b, base + o)); }
        }
        // Unbound bindings (a disabled bias, an unused mode's buffer) each get their own 256-byte range of
        // one dummy buffer, so no two ops ever share bytes through one (sync validation sees them all).
        let unused: usize = self.ops.iter().map(|o| o.kernel.bindings() as usize - o.binds.len()).sum();
        let dummy = dev.alloc(Residence::Gtt, 256 * unused.max(1) as u64)?;
        let mut owned_index = vec![None; self.tensors.len()];
        {
            let mut i = 0;
            for (t, def) in self.tensors.iter().enumerate() {
                if def.view.is_none() && def.external.is_none() && def.kind != Kind::Intermediate && !(self.prune_unbound && first[t] == usize::MAX) { owned_index[t] = Some(i); i += 1; }
            }
            for t in 0..self.tensors.len() {
                if let Some((r, _)) = self.tensors[t].view { owned_index[t] = owned_index[r as usize]; }
            }
        }
        let view_off: Vec<u64> = self.tensors.iter().map(|d| d.view.map(|v| v.1).unwrap_or(0)).collect();
        let mut pipes = Vec::with_capacity(n_ops);
        for op in &self.ops { pipes.push(dev.pipeline(op.kernel, &op.entries, op.subgroup)?); }
        if let Some(path) = std::env::var_os("SPIRIVIA_DUMP_OPS") { self.dump_ops(std::path::Path::new(&path), &pipes)?; }
        // resolved byte ranges per op binding
        let mut resolved: Vec<Vec<(u32, BufRef, u64, u64, bool, bool)>> = Vec::with_capacity(n_ops);
        for op in &self.ops {
            let mut v = Vec::new();
            for b in &op.binds {
                let (r, base) = refs[b.t as usize].ok_or_else(|| Error::Plan(format!("{}: tensor {} unplaced", op.label, self.tensors[b.t as usize].name)))?;
                let tb = self.tensors[b.t as usize].bytes;
                let len = if b.len == 0 { tb - b.off } else { b.len };
                let align = dev.caps().storage_align;
                if (base + b.off) % align != 0 {
                    return Err(Error::Plan(format!("{}: binding {} at byte {} of {} is not a multiple of this device's minStorageBufferOffsetAlignment {align} (build with Builder::for_device)", op.label, b.binding, base + b.off, self.tensors[b.t as usize].name)));
                }
                v.push((b.binding, r, base + b.off, len, b.read, b.write));
            }
            resolved.push(v);
        }
        let mut prog = Program {
            ops: self.ops, pipes, resolved, dummy, arena, owned, owned_index, view_off, ext: refs, slices: (0..n_ops).map(|i| i..i + 1).collect(),
            recording: None, arena_bytes, measured: None, slice_ms: None, omit_barriers: self.omit_barriers_for_test, barriers: 0,
        };
        prog.record(dev)?;
        Ok(prog)
    }
}

/// A recorded program plus its buffers. Running it twice does the same thing twice.
pub struct Program {
    ops: Vec<OpDef>,
    pipes: Vec<Pipeline>,
    resolved: Vec<Vec<(u32, BufRef, u64, u64, bool, bool)>>,
    dummy: Buffer,
    arena: Option<Buffer>,
    owned: Vec<Buffer>,
    owned_index: Vec<Option<usize>>,
    view_off: Vec<u64>,
    ext: Vec<Option<(BufRef, u64)>>,
    /// op index ranges, one per submission
    pub slices: Vec<std::ops::Range<usize>>,
    recording: Option<Recording>,
    pub arena_bytes: u64,
    /// per-op GPU seconds from `calibrate`
    pub measured: Option<Vec<f64>>,
    /// the budget `calibrate` packed to
    slice_ms: Option<f64>,
    omit_barriers: bool,
    pub barriers: usize,
}

/// `slices_s`: every submission admitted by the ceiling, in order; `overruns_ms`: the refused ones (each
/// ran in full, then the rest of the run was re-split smaller). `gpu_s` counts both.
#[derive(Clone, Debug)]
pub struct RunStats { pub gpu_s: f64, pub slices_s: Vec<f64>, pub overruns_ms: Vec<f64> }

impl RunStats { pub fn max_slice_ms(&self) -> f64 { self.slices_s.iter().cloned().fold(0.0, f64::max) * 1e3 } }

fn overlap(a: &(BufRef, u64, u64), b: &(BufRef, u64, u64)) -> bool { a.0.id == b.0.id && a.1 < b.1 + b.2 && b.1 < a.1 + a.2 }

impl Program {
    fn record(&mut self, dev: &mut Device) -> Result<(), Error> {
        if let Some(r) = self.recording.take() { dev.free_recording(r); }
        let (rec, barriers) = self.build_recording(dev, &self.slices)?;
        self.barriers = barriers;
        self.recording = Some(rec);
        Ok(())
    }

    /// Record `slices` (contiguous op ranges; the first need not start at op 0: each submission is waited
    /// for, so a recording may begin at any slice boundary). Returns it and its barrier count.
    fn build_recording(&self, dev: &mut Device, slices: &[std::ops::Range<usize>]) -> Result<(Recording, usize), Error> {
        let mut steps = Vec::new();
        let mut pend_w: Vec<(BufRef, u64, u64)> = Vec::new();
        let mut pend_r: Vec<(BufRef, u64, u64)> = Vec::new();
        let mut barriers = 0;
        let dummy = Device::handle(&self.dummy);
        let mut next_dummy = 0u64;
        for (si, sl) in slices.iter().enumerate() {
            if si > 0 { steps.push(Step::Slice); pend_w.clear(); pend_r.clear(); }
            for i in sl.clone() {
                let binds = &self.resolved[i];
                let need = binds.iter().any(|(_, r, o, l, rd, wr)| {
                    let x = (*r, *o, *l);
                    (*rd && pend_w.iter().any(|p| overlap(p, &x))) || (*wr && (pend_w.iter().any(|p| overlap(p, &x)) || pend_r.iter().any(|p| overlap(p, &x))))
                });
                if need && !self.omit_barriers {
                    let mut ranges: Vec<_> = pend_w.iter().map(|(r, o, l)| (r.buf, *o, *l)).collect();
                    ranges.sort_by_key(|x| (x.0, x.1));
                    ranges.dedup();
                    steps.push(Step::Barrier(ranges));
                    barriers += 1;
                    pend_w.clear();
                    pend_r.clear();
                }
                let nb = self.ops[i].kernel.bindings() as usize;
                let mut bufs: Vec<Option<(ash::vk::Buffer, u64, u64)>> = vec![None; nb];
                for (b, r, o, l, rd, wr) in binds {
                    bufs[*b as usize] = Some((r.buf, *o, *l));
                    if *rd { pend_r.push((*r, *o, *l)); }
                    if *wr { pend_w.push((*r, *o, *l)); }
                }
                let bufs: Vec<(ash::vk::Buffer, u64, u64)> = bufs.into_iter().map(|b| b.unwrap_or_else(|| { let o = next_dummy; next_dummy += 256; (dummy.buf, o, 256) })).collect();
                let op = &self.ops[i];
                steps.push(Step::Dispatch { pipeline: self.pipes[i].clone(), buffers: bufs, push: op.push.clone(), groups: op.groups });
            }
        }
        Ok((dev.record(&steps)?, barriers))
    }

    /// Pack ops `from..n` into slices of at most `budget_ms` calibrated time (one op per slice without
    /// calibration, or where one op alone exceeds the budget).
    fn split_from(&self, from: usize, budget_ms: f64) -> Vec<std::ops::Range<usize>> {
        let n = self.ops.len();
        let Some(m) = &self.measured else { return (from..n).map(|i| i..i + 1).collect() };
        let mut out = Vec::new();
        let (mut start, mut acc) = (from, 0.0);
        for (i, t) in m.iter().enumerate().take(n).skip(from) {
            let ms = t * 1e3;
            if acc > 0.0 && acc + ms > budget_ms { out.push(start..i); start = i; acc = 0.0; }
            acc += ms;
        }
        if start < n { out.push(start..n); }
        out
    }

    /// Calibrated time of the largest slice: the budget the current packing actually uses.
    fn packed_ms(&self) -> f64 {
        let Some(m) = &self.measured else { return 0.0 };
        let largest = self.slices.iter().map(|s| m[s.clone()].iter().sum::<f64>() * 1e3).fold(0.0, f64::max);
        self.slice_ms.map_or(largest, |b| b.min(largest))
    }

    fn refused(&self, slices: &[std::ops::Range<usize>], si: usize, ms: f64, dev: &Device) -> String {
        let ops: Vec<String> = slices[si].clone().map(|i| match &self.measured { Some(m) => format!("{} (calibrated {:.2} ms)", self.ops[i].label, m[i] * 1e3), None => self.ops[i].label.clone() }).collect();
        format!("a submission took {ms:.2} ms of GPU time (ceiling {:?}): ops {ops:?}", dev.caps().ceiling)
    }

    /// Run every op in its own submission, read the timestamps, and pack ops into slices of at most
    /// `slice_ms` measured GPU time (an op over `slice_ms` gets its own slice; over the device's ceiling
    /// it is an error). Splitting changes nothing in the dispatch sequence, so it changes no bits.
    pub fn calibrate(&mut self, dev: &mut Device, slice_ms: f64) -> Result<RunStats, Error> {
        let ceiling = dev.caps().ceiling;
        if !ceiling.admits(slice_ms) { return Err(Error::SliceBudget(format!("slice_ms {slice_ms} above the ceiling {ceiling:?}"))); }
        let n = self.ops.len();
        if self.slices.len() != n { self.slices = (0..n).map(|i| i..i + 1).collect(); self.record(dev)?; }
        // a CPU device (lavapipe) compiles each pipeline at its first dispatch and its timestamps
        // include that (100-200 ms for one gemv): warm up once, so the measured times are execution
        let cpu = dev.caps().vendor == crate::caps::Vendor::Cpu;
        if cpu { self.run_unchecked(dev)?; }
        // every op alone: a refused op means its reading (and maybe others') is a stall, so the whole
        // measurement is retaken after a pause, at most MAX_OVERRUNS times
        let mut refusals = Vec::new();
        let per = loop {
            let rec = self.recording.as_ref().ok_or_else(|| Error::Plan("not recorded".into()))?;
            let (s, over) = dev.run_slices_until(rec, 0)?;
            if !over { break s; }
            let m = self.refused(&self.slices, s.len() - 1, s[s.len() - 1] * 1e3, dev);
            eprintln!("spirivia-infer calibrate: refused ({} of {MAX_OVERRUNS}): {m}; re-measuring", refusals.len() + 1);
            refusals.push(m);
            if refusals.len() >= MAX_OVERRUNS { return Err(Error::SliceBudget(format!("calibrate: {MAX_OVERRUNS} measurements refused by the ceiling (persistent contention, or an op over it alone): {refusals:?}"))); }
            std::thread::sleep(std::time::Duration::from_millis(OVERRUN_PAUSE_MS));
        };
        let st = RunStats { gpu_s: per.iter().sum(), slices_s: per.clone(), overruns_ms: Vec::new() };
        let mut slices = Vec::new();
        let mut start = 0;
        let mut acc = 0.0;
        for (i, t) in per.iter().enumerate() {
            let ms = t * 1e3;
            // CPU devices: per-op times do not add up inside one submission (lavapipe ran 1.8 ms ops
            // packed to a 16 ms budget in 79 ms), so every op keeps its own submission there
            if acc > 0.0 && (cpu || acc + ms > slice_ms) { slices.push(start..i); start = i; acc = 0.0; }
            acc += ms;
        }
        if start < n { slices.push(start..n); }
        self.slices = slices;
        self.measured = Some(per);
        self.slice_ms = Some(slice_ms);
        self.record(dev)?;
        Ok(st)
    }

    /// Re-record under the given slices (contiguous, covering every op once). Test hook: T7 packs two
    /// dependent ops into one submission on devices whose `calibrate` keeps one op per submission.
    pub fn repack_for_test(&mut self, dev: &mut Device, slices: Vec<std::ops::Range<usize>>) -> Result<(), Error> {
        let mut next = 0;
        for s in &slices { if s.start != next || s.end <= s.start { return Err(Error::Plan(format!("slices {slices:?} not contiguous"))); } next = s.end; }
        if next != self.ops.len() { return Err(Error::Plan(format!("slices {slices:?} do not cover {} ops", self.ops.len()))); }
        self.slices = slices;
        self.record(dev)
    }

    /// Submit each slice and wait. A slice measured over the ceiling is refused: nothing more is
    /// submitted at this packing. Its work did complete (a submission is waited for in full), so after
    /// `OVERRUN_PAUSE_MS` the run resumes at the next op with the remaining ops re-split at half the
    /// budget (halving again on each refusal, down to one op per submission), in a recording made for
    /// that remainder; the program's own packing is untouched. The op sequence is the same, so the
    /// outputs are the same bits. After `MAX_OVERRUNS` refusals in one run it fails with
    /// `Error::SliceBudget`.
    pub fn run(&self, dev: &mut Device) -> Result<RunStats, Error> {
        let rec = self.recording.as_ref().ok_or_else(|| Error::Plan("not recorded".into()))?;
        let n = self.ops.len();
        let (mut s, mut over) = dev.run_slices_until(rec, 0)?;
        let mut st = RunStats { gpu_s: 0.0, slices_s: Vec::new(), overruns_ms: Vec::new() };
        let mut cur: Vec<std::ops::Range<usize>> = Vec::new();
        let mut refusals = Vec::new();
        let mut budget = self.packed_ms();
        loop {
            st.gpu_s += s.iter().sum::<f64>();
            if !over { st.slices_s.extend(s); return Ok(st); }
            let last = s.pop().unwrap();
            st.slices_s.extend(s.iter().copied());
            st.overruns_ms.push(last * 1e3);
            let si = s.len();
            let next = if cur.is_empty() { self.slices[si].end } else { cur[si].end };
            let m = self.refused(if cur.is_empty() { &self.slices } else { &cur }, si, last * 1e3, dev);
            refusals.push(m);
            if refusals.len() >= MAX_OVERRUNS {
                return Err(Error::SliceBudget(format!("{MAX_OVERRUNS} submissions in one run refused by the ceiling, the last at op {next} of {n} after re-splitting down to {budget:.2} ms (persistent contention): {refusals:?}")));
            }
            if next == n { eprintln!("spirivia-infer run: refused the last slice ({}); its work completed", refusals.last().unwrap()); return Ok(st); }
            budget /= 2.0;
            cur = self.split_from(next, budget);
            eprintln!("spirivia-infer run: refused ({} of {MAX_OVERRUNS}): {}; resuming at op {next} of {n} in {} slices of at most {budget:.2} ms", refusals.len(), refusals.last().unwrap(), cur.len());
            std::thread::sleep(std::time::Duration::from_millis(OVERRUN_PAUSE_MS));
            let (r, _) = self.build_recording(dev, &cur)?;
            let res = dev.run_slices_until(&r, 0);
            dev.free_recording(r);
            (s, over) = res?;
        }
    }

    /// `run` without the after-the-fact ceiling check (diagnostics: which slice overran).
    pub fn run_unchecked(&self, dev: &mut Device) -> Result<RunStats, Error> {
        let rec = self.recording.as_ref().ok_or_else(|| Error::Plan("not recorded".into()))?;
        let s = dev.run_slices(rec)?;
        Ok(RunStats { gpu_s: s.iter().sum(), slices_s: s, overruns_ms: Vec::new() })
    }

    fn buffer_of(&self, t: T) -> Result<(&Buffer, u64), Error> {
        if let Some(i) = self.owned_index[t as usize] { return Ok((&self.owned[i], self.view_off[t as usize])); }
        if let (Some(a), Some((_, off))) = (&self.arena, self.ext[t as usize]) {
            if self.ext[t as usize].map(|e| e.0.id) == Some(Device::handle(a).id) { return Ok((a, off)); }
        }
        Err(Error::Plan(format!("tensor {t} is external; write its own buffer")))
    }

    /// Write host bytes into a tensor (inputs, params, weights owned by the program).
    pub fn write(&self, dev: &mut Device, t: T, offset: u64, data: &[u8]) -> Result<(), Error> {
        let (b, base) = self.buffer_of(t)?;
        dev.upload(b, base + offset, data)
    }

    pub fn read(&self, dev: &mut Device, t: T, offset: u64, len: u64) -> Result<Vec<u8>, Error> {
        let (b, base) = self.buffer_of(t)?;
        dev.download(b, base + offset, len)
    }

    /// The pipelines this program uses (their binary hashes enter `Backend`).
    pub fn pipelines(&self) -> &[Pipeline] { &self.pipes }
    pub fn op_labels(&self) -> Vec<&str> { self.ops.iter().map(|o| o.label.as_str()).collect() }
    /// Each op's label, kernel and spec entries (the order and tile the schedule chose).
    pub fn op_specs(&self) -> Vec<(&str, &'static str, &[(u32, u32)])> { self.ops.iter().map(|o| (o.label.as_str(), o.kernel.name(), o.entries.as_slice())).collect() }
    pub fn est_s(&self) -> f64 { self.ops.iter().map(|o| o.est_s).sum() }
    /// Per-op pessimistic estimates (seconds), in op order.
    pub fn ops_est(&self) -> Vec<f64> { self.ops.iter().map(|o| o.est_s).collect() }

    pub fn free(mut self, dev: &mut Device) {
        if let Some(r) = self.recording.take() { dev.free_recording(r); }
        for b in self.owned.drain(..) { dev.free(b); }
        if let Some(a) = self.arena.take() { dev.free(a); }
        dev.free(self.dummy);
    }
}

fn gcd(a: u64, b: u64) -> u64 { if b == 0 { a } else { gcd(b, a % b) } }
fn lcm(a: u64, b: u64) -> u64 { a / gcd(a, b) * b }

/// Pessimistic time estimate of an op from its flops and bytes moved.
pub fn est(flops: f64, bytes: f64) -> f64 { flops / EST_FLOPS + bytes / EST_BYTES_PER_S }
pub fn est_gemm(flops: f64, bytes: f64) -> f64 { flops / EST_GEMM_FLOPS + bytes / EST_BYTES_PER_S }
