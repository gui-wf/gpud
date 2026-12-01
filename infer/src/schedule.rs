//! Schedules: how each contract runs on this device. The single owner of every device choice.
//!
//! A model states a contract (the generated `<Kernel>Contract`, or `ops::Gemm` for the GEMM family, plus
//! the dims that are not rows) and the rows. A schedule supplies the kernel's `//@order` constants (which
//! decide bits) and its `//@tile` constants (which do not). The invariant lives in the data: a `Choice`
//! holds ONE order per contract and tilings by row range, so a batch or bucket can move tiling and never
//! order (batch invariance by construction, with per-bucket tuning).
//!
//! Precedence per contract: the shipped table for this device (pci vendor:device, driver id), else the
//! stored record (one JSON file per contract under `<cache>/tuning/<device key>/`, written once by tmp +
//! rename and never rewritten under its key, which includes SRC_HASH), else tune now. Tuning happens in
//! `Builder::finish`, before anything runs, so nothing is ever computed under an untuned choice.

use crate::vk::{Axis, Kernel};
use crate::Error;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// What a lookup is keyed by: the family (a kernel name, or "gemm"), the contract's semantic constants
/// and the contract dims that are not rows (N and K for a GEMM or GEMV, W for a norm...). Never rows.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key(pub String);

impl Key {
    pub fn new(family: &str, contract: &[(u32, u32)], dims: &[u32]) -> Key {
        let c: Vec<String> = contract.iter().map(|(i, v)| format!("{i}={v}")).collect();
        let d: Vec<String> = dims.iter().map(|x| x.to_string()).collect();
        Key(format!("{family}|{}|{}", c.join(","), d.join(",")))
    }
    pub fn family(&self) -> &str { self.0.split('|').next().unwrap_or("") }
}

/// A complete device choice for one op: the kernel (the GEMM family has three) and its order and tile
/// constants (id, value). The contract's constants are merged in by the caller.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Schedule { pub kernel: Kernel, pub order: Vec<(u32, u32)>, pub tile: Vec<(u32, u32)> }

impl Schedule {
    /// Contract entries plus this schedule's: the full specialization.
    pub fn entries(&self, contract: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut e: Vec<(u32, u32)> = contract.to_vec();
        e.extend_from_slice(&self.order);
        e.extend_from_slice(&self.tile);
        e
    }
    /// Checks every order and tile id is one the kernel annotates as such.
    pub fn validate(&self) -> Result<(), String> {
        let axes = self.kernel.axes();
        for (set, want) in [(&self.order, Axis::Order), (&self.tile, Axis::Tile)] {
            for (id, _) in set.iter() {
                if !axes.iter().any(|(a, ax)| a == id && *ax == want) { return Err(format!("{}: constant {id} is not a {want:?} axis", self.kernel.name())); }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub kernel: Kernel,
    pub order: Vec<(u32, u32)>,
    /// (rows up to, tile), ascending; rows beyond the last range take the last tile
    pub by_rows: Vec<(u32, Vec<(u32, u32)>)>,
}

impl Choice {
    pub fn at(&self, rows: u32) -> Schedule {
        let tile = self.by_rows.iter().find(|(r, _)| rows <= *r).or(self.by_rows.last()).map(|t| t.1.clone()).unwrap_or_default();
        Schedule { kernel: self.kernel, order: self.order.clone(), tile }
    }
}

/// Where a choice came from (reported by `spirivia-infer facts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source { Shipped, Stored, Tuned }

pub struct Schedules {
    pub device_key: String,
    shipped: BTreeMap<Key, Choice>,
    learned: BTreeMap<Key, (Choice, Source)>,
    store: Option<PathBuf>,
    pub rates: crate::plan::Rates,
    /// rates shipped for this device or measured on it (else the tuner measures them first)
    pub rates_measured: bool,
}

/// Tables shipped in the crate, by (pci vendor, pci device, driver id). Each is generated from the
/// choices the models made when they named them by hand, so selection reproduces those programs.
const SHIPPED: &[(u32, u32, u32, &str)] = &[(0x1002, 0x1114, 3, include_str!("tuning/radv-1002-1114.json"))];

fn parse_pairs(v: &serde_json::Value) -> Vec<(u32, u32)> {
    v.as_array().map(|a| a.iter().filter_map(|p| Some((p.get(0)?.as_u64()? as u32, p.get(1)?.as_u64()? as u32))).collect()).unwrap_or_default()
}
fn pairs_json(p: &[(u32, u32)]) -> serde_json::Value { serde_json::Value::Array(p.iter().map(|(a, b)| serde_json::json!([a, b])).collect()) }

fn kernel_by_name(n: &str) -> Option<Kernel> { Kernel::ALL.iter().copied().find(|k| k.name() == n) }

pub fn choice_from_json(v: &serde_json::Value) -> Result<(Key, Choice), String> {
    let key = Key(v["key"].as_str().ok_or("entry without key")?.to_string());
    let kernel = kernel_by_name(v["kernel"].as_str().ok_or("entry without kernel")?).ok_or_else(|| format!("unknown kernel in {}", key.0))?;
    let order = parse_pairs(&v["order"]);
    let by_rows = v["rows"].as_array().ok_or("entry without rows")?.iter()
        .map(|r| Ok((r[0].as_u64().ok_or("rows bound")? as u32, parse_pairs(&r[1])))).collect::<Result<Vec<_>, String>>()?;
    let c = Choice { kernel, order, by_rows };
    for (_, t) in &c.by_rows { Schedule { kernel, order: c.order.clone(), tile: t.clone() }.validate()?; }
    Ok((key, c))
}

pub fn choice_to_json(k: &Key, c: &Choice) -> serde_json::Value {
    serde_json::json!({ "key": k.0, "kernel": c.kernel.name(), "order": pairs_json(&c.order),
        "rows": c.by_rows.iter().map(|(r, t)| serde_json::json!([r, pairs_json(t)])).collect::<Vec<_>>() })
}

fn parse_table(text: &str) -> Result<(BTreeMap<Key, Choice>, Option<crate::plan::Rates>), String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let mut m = BTreeMap::new();
    for e in v["entries"].as_array().ok_or("table without entries")? {
        let (k, c) = choice_from_json(e)?;
        if m.insert(k.clone(), c).is_some() { return Err(format!("duplicate key {}", k.0)); }
    }
    let r = &v["rates"];
    let rates = r.get("flops").map(|_| crate::plan::Rates {
        flops: r["flops"].as_f64().unwrap_or(0.0), gemm_flops: r["gemm_flops"].as_f64().unwrap_or(0.0),
        blk_flops: r["blk_flops"].as_f64().unwrap_or(0.0), bytes_per_s: r["bytes_per_s"].as_f64().unwrap_or(0.0) });
    Ok((m, rates))
}

/// The shipped table for a device, if one exists (parsed and validated).
pub fn shipped(caps: &crate::caps::Caps) -> Result<Option<(BTreeMap<Key, Choice>, Option<crate::plan::Rates>)>, String> {
    for (v, d, drv, text) in SHIPPED {
        if caps.pci == (*v, *d) && caps.driver_id == *drv && caps.flavor == crate::caps::Flavor::Strict { return parse_table(text).map(Some); }
    }
    Ok(None)
}

impl Schedules {
    pub fn open(caps: &crate::caps::Caps, cache_dir: Option<&std::path::Path>) -> Result<Schedules, Error> {
        let device_key = caps.device_key();
        let (shipped, rates) = shipped(caps).map_err(|e| Error::Plan(format!("shipped tuning table: {e}")))?.unwrap_or_default();
        let store = cache_dir.map(|d| d.join("tuning").join(&device_key));
        let mut s = Schedules { device_key, shipped, learned: BTreeMap::new(), store, rates: rates.unwrap_or(crate::plan::Rates::RADV_860M), rates_measured: rates.is_some() };
        if rates.is_none() {
            // rates measured by an earlier tuning run on this device, if any
            if let Some(r) = s.store.as_ref().and_then(|d| std::fs::read_to_string(d.join("rates.json")).ok()).and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) {
                s.rates = crate::plan::Rates { flops: r["flops"].as_f64().unwrap_or(0.0), gemm_flops: r["gemm_flops"].as_f64().unwrap_or(0.0), blk_flops: r["blk_flops"].as_f64().unwrap_or(0.0), bytes_per_s: r["bytes_per_s"].as_f64().unwrap_or(0.0) };
                s.rates_measured = s.rates.flops > 0.0 && s.rates.bytes_per_s > 0.0;
            }
        }
        Ok(s)
    }

    fn record_path(&self, k: &Key) -> Option<PathBuf> {
        let h = blake3::hash(format!("{}\n{}", crate::backend::SRC_HASH, k.0).as_bytes()).to_hex();
        self.store.as_ref().map(|d| d.join(format!("{}.json", &h[..32])))
    }

    /// Lookup without tuning: shipped, then learned in this process, then the stored record.
    pub fn get(&mut self, k: &Key, rows: u32) -> Option<(Schedule, Source)> {
        if let Some(c) = self.shipped.get(k) { return Some((c.at(rows), Source::Shipped)); }
        if let Some((c, s)) = self.learned.get(k) {
            if c.by_rows.iter().any(|(r, _)| *r >= rows) || *s != Source::Tuned { return Some((c.at(rows), *s)); }
            return None; // tuned for smaller rows only: tune this bucket too (same order)
        }
        let p = self.record_path(k)?;
        let t = std::fs::read_to_string(&p).ok()?;
        let (rk, c) = choice_from_json(&serde_json::from_str(&t).ok()?).ok()?;
        if rk != *k { return None; }
        let sch = c.at(rows);
        self.learned.insert(k.clone(), (c, Source::Stored));
        Some((sch, Source::Stored))
    }

    /// The fixed order of a contract when one is already decided (any source), so a new row bucket
    /// tunes only its tiling under it.
    pub fn order_of(&self, k: &Key) -> Option<(Kernel, Vec<(u32, u32)>)> {
        self.shipped.get(k).or(self.learned.get(k).map(|x| &x.0)).map(|c| (c.kernel, c.order.clone()))
    }

    /// Record a tuned choice (merging a new row bucket into an existing order) and persist it.
    pub fn learn(&mut self, k: &Key, c: Choice) -> Result<(), Error> {
        let merged = match self.learned.remove(k) {
            Some((mut old, _)) if old.kernel == c.kernel && old.order == c.order => {
                for (r, t) in c.by_rows { if !old.by_rows.iter().any(|x| x.0 == r) { old.by_rows.push((r, t)); } }
                old.by_rows.sort_by_key(|x| x.0);
                old
            }
            Some((old, _)) => return Err(Error::Plan(format!("{}: tuned order {:?} differs from the decided {:?}", k.0, c.order, old.order))),
            None => c,
        };
        if let Some(p) = self.record_path(k) {
            std::fs::create_dir_all(p.parent().unwrap())?;
            let tmp = p.with_extension(format!("tmp{}", std::process::id()));
            std::fs::write(&tmp, serde_json::to_vec_pretty(&choice_to_json(k, &merged)).unwrap())?;
            std::fs::rename(&tmp, &p)?;
        }
        self.learned.insert(k.clone(), (merged, Source::Tuned));
        Ok(())
    }

    pub fn set_rates(&mut self, r: crate::plan::Rates) -> Result<(), Error> {
        self.rates = r;
        self.rates_measured = true;
        if let Some(d) = &self.store {
            std::fs::create_dir_all(d)?;
            let tmp = d.join(format!("rates.json.tmp{}", std::process::id()));
            std::fs::write(&tmp, serde_json::to_vec(&serde_json::json!({ "flops": r.flops, "gemm_flops": r.gemm_flops, "blk_flops": r.blk_flops, "bytes_per_s": r.bytes_per_s })).unwrap())?;
            std::fs::rename(&tmp, d.join("rates.json"))?;
        }
        Ok(())
    }

    pub fn shipped_len(&self) -> usize { self.shipped.len() }
    /// This device's tuning store (`<cache>/tuning/<device key>/`), when the device has a cache dir.
    pub fn store_dir(&self) -> Option<&std::path::Path> { self.store.as_deref() }
}
