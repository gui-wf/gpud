//! Pack-time weight blobs (graft 2). A checkpoint is converted once into the layouts the kernels read:
//! f16 row-major (K3, K6, K7), f16 16x16 tiles for K1's `B_TILED` path, f32 where the precision plan
//! says so, int8 rows with per-row f32 scales (K3 `W_I8`, a separate Precision). The blob is
//! content-addressed by (checkpoint hash, pack rev, pack options); that address enters `Backend`. A
//! cold start reads the blob (mmap, page cache) and copies it into device memory; no conversion runs.
//!
//! File layout (little endian):
//!   "SPWBLOB1" | u32 pack_rev | u32 reserved | u64 index_len | [32] blake3(index) | index (JSON)
//!   | zero pad to 4096 | entries, each starting at a 4096-byte boundary.
//! The index records each entry's name, format, logical shape, offset, length and blake3(data).

use crate::Error;
use crate::vk::{Buffer, Device, Residence};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Bump when any packing rule changes: it enters the content address.
pub const PACK_REV: u32 = 1;
const MAGIC: &[u8; 8] = b"SPWBLOB1";
const ALIGN: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format { F16Rows, F16Tiled, F32, I8Rows }

impl Format {
    fn tag(self) -> &'static str { match self { Format::F16Rows => "f16", Format::F16Tiled => "f16t16", Format::F32 => "f32", Format::I8Rows => "i8r" } }
    fn from_tag(s: &str) -> Option<Format> { Some(match s { "f16" => Format::F16Rows, "f16t16" => Format::F16Tiled, "f32" => Format::F32, "i8r" => Format::I8Rows, _ => return None }) }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub format: Format,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub len: u64,
    /// int8 only: byte offset (within the entry) of the per-row f32 scales
    pub scale_offset: u64,
    pub hash: [u8; 32],
}

/// f16 bits of every value, round to nearest even.
/// The K1 split pair of f32 values: hi = f16(x), lo = f16((x - hi) * 2^11) (the B_SPLIT layout).
pub fn split_f16(v: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let hi: Vec<f32> = v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect();
    let lo = v.iter().zip(&hi).map(|(x, h)| half::f16::from_f32((x - h) * 2048.0).to_f32()).collect();
    (hi, lo)
}

pub fn to_f16(v: &[f32]) -> Vec<u16> { v.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect() }

/// The K1 `B_TILED` layout of an n x k row-major f16 matrix: tile (nt, kt) at ((nt * KT) + kt) * 256,
/// element (row r, col c) of the tile at r * 16 + c; n and k padded to 16 with +0.0.
pub fn tile16(n: usize, k: usize, w: &[u16]) -> Vec<u16> {
    let (nt, kt) = (n.div_ceil(16), k.div_ceil(16));
    let mut out = vec![0u16; nt * kt * 256];
    for r in 0..n {
        for c in 0..k {
            out[((r / 16) * kt + c / 16) * 256 + (r % 16) * 16 + c % 16] = w[r * k + c];
        }
    }
    out
}

/// Symmetric per-row int8: scale = max|w| / 127, q = round-half-even(w / scale). Rows of zeros get
/// scale 0 and q 0.
pub fn quant_i8_rows(n: usize, k: usize, w: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; n * k];
    let mut s = vec![0f32; n];
    for r in 0..n {
        let m = w[r * k..(r + 1) * k].iter().fold(0f32, |a, b| a.max(b.abs()));
        if m == 0.0 { continue; }
        let sc = m / 127.0;
        s[r] = sc;
        for c in 0..k { q[r * k + c] = ((w[r * k + c] / sc) as f64).round_ties_even().clamp(-127.0, 127.0) as i8; }
    }
    (q, s)
}

fn pack_bytes(format: Format, shape: &[u64], v: &[f32]) -> Result<(Vec<u8>, u64), Error> {
    let two_d = || -> Result<(usize, usize), Error> {
        match shape { [n, k] => Ok((*n as usize, *k as usize)), _ => Err(Error::Blob(format!("{format:?} needs a 2-D tensor, got {shape:?}"))) }
    };
    Ok(match format {
        Format::F32 => (v.iter().flat_map(|x| x.to_le_bytes()).collect(), 0),
        Format::F16Rows => (to_f16(v).iter().flat_map(|x| x.to_le_bytes()).collect(), 0),
        Format::F16Tiled => { let (n, k) = two_d()?; (tile16(n, k, &to_f16(v)).iter().flat_map(|x| x.to_le_bytes()).collect(), 0) }
        Format::I8Rows => {
            let (n, k) = two_d()?;
            if k % 16 != 0 { return Err(Error::Blob(format!("int8 rows need k % 16 == 0, got {k}"))); }
            let (q, s) = quant_i8_rows(n, k, v);
            let mut b: Vec<u8> = q.iter().map(|x| *x as u8).collect();
            let so = (b.len() as u64).div_ceil(16) * 16;
            b.resize(so as usize, 0);
            b.extend(s.iter().flat_map(|x| x.to_le_bytes()));
            (b, so)
        }
    })
}

/// blake3 over the checkpoint files' bytes (sorted by name, length-prefixed).
pub fn checkpoint_hash(files: &[PathBuf]) -> Result<[u8; 32], Error> {
    let mut fs = files.to_vec();
    fs.sort();
    let mut h = blake3::Hasher::new();
    for f in &fs {
        let file = std::fs::File::open(f)?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        h.update(&(map.len() as u64).to_le_bytes());
        h.update(&map);
    }
    Ok(*h.finalize().as_bytes())
}

/// The content address: blake3(checkpoint hash, pack rev, options text).
pub fn address(checkpoint: &[u8; 32], options: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"spirivia-infer blob\0");
    h.update(checkpoint);
    h.update(&PACK_REV.to_le_bytes());
    h.update(options.as_bytes());
    *h.finalize().as_bytes()
}

/// A source file's identity: a Hugging Face cache file is stored under its sha256 (the blob the
/// snapshot links to), so its name is its content hash; any other file is hashed (blake3).
pub fn source_id(file: &Path) -> Result<[u8; 32], Error> {
    let real = std::fs::canonicalize(file)?;
    let name = real.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if name.len() == 64 && name.chars().all(|c| c.is_ascii_hexdigit()) {
        return Ok(*blake3::hash(format!("sha256:{name}").as_bytes()).as_bytes());
    }
    checkpoint_hash(&[real])
}

/// The cache file a checkpoint packs into: `<cache>/<stem>-<address>.blob`, the address over the
/// sources' content identities (in order), the pack rev and the pack options.
pub fn cache_path(cache: &Path, stem: &str, sources: &[PathBuf], options: &str) -> Result<PathBuf, Error> {
    let id = if let [one] = sources { source_id(one)? } else {
        let mut h = blake3::Hasher::new();
        for s in sources { h.update(&source_id(s)?); }
        *h.finalize().as_bytes()
    };
    let addr = address(&id, options);
    Ok(cache.join(format!("{stem}-{}.blob", &blake3::Hash::from(addr).to_hex()[..32])))
}

fn open_verified(path: &Path) -> Result<Blob, Error> { let b = Blob::open(path)?; b.verify()?; Ok(b) }

/// The verified blob of a checkpoint, packed on first use: an existing cache file is opened and every
/// entry checked against the index; a missing or corrupt one is (re)packed by `pack` into a private
/// temporary file, verified, and renamed into place (a reader never sees a partial blob).
pub fn cached(cache: &Path, stem: &str, sources: &[PathBuf], options: &str, pack: impl FnOnce(&Path) -> Result<(), Error>) -> Result<PathBuf, Error> {
    for s in sources { if !s.exists() { return Err(Error::Input(format!("checkpoint {} does not exist", s.display()))); } }
    let path = cache_path(cache, stem, sources, options)?;
    if path.exists() {
        match open_verified(&path) {
            Ok(_) => return Ok(path),
            Err(e) => { eprintln!("spirivia-infer: {}: {e}; repacking", path.display()); std::fs::remove_file(&path)?; }
        }
    }
    std::fs::create_dir_all(cache)?;
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    let tmp = cache.join(format!(".{name}.{}.partial.blob", std::process::id()));
    let t0 = std::time::Instant::now();
    let r = pack(&tmp).and_then(|_| open_verified(&tmp).map(drop)).and_then(|_| std::fs::rename(&tmp, &path).map_err(Error::from));
    if r.is_err() {
        for x in [tmp.clone(), tmp.with_extension("tmp"), tmp.with_extension("data.tmp")] { let _ = std::fs::remove_file(x); }
    }
    r?;
    eprintln!("spirivia-infer: packed {} in {:.1} s", path.display(), t0.elapsed().as_secs_f64());
    Ok(path)
}

/// Read a safetensors tensor as f32 (F32, F16, BF16 sources).
pub fn tensor_f32(t: &safetensors::tensor::TensorView<'_>) -> Result<Vec<f32>, Error> {
    use safetensors::Dtype;
    let d = t.data();
    Ok(match t.dtype() {
        Dtype::F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        Dtype::F16 => d.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
        Dtype::BF16 => d.chunks_exact(2).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
        other => return Err(Error::Blob(format!("unsupported dtype {other:?}"))),
    })
}

/// Pack named tensors into a blob at `path`. `rule` picks each tensor's format (and may skip it).
pub fn write(path: &Path, tensors: &[(String, Vec<u64>, Vec<f32>)], rule: impl Fn(&str, &[u64]) -> Option<Format>) -> Result<Vec<Entry>, Error> {
    let specs: Vec<(String, Vec<u64>)> = tensors.iter().map(|(n, s, _)| (n.clone(), s.clone())).collect();
    write_with(path, &specs, |i| Ok(tensors[i].2.clone()), rule)
}

/// The streaming form of `write`: tensor `i` of `specs` is fetched (converted to f32) only when it is
/// packed, and its packed bytes go straight to disk, so a checkpoint larger than RAM packs in one pass.
pub fn write_with(path: &Path, specs: &[(String, Vec<u64>)], mut fetch: impl FnMut(usize) -> Result<Vec<f32>, Error>, rule: impl Fn(&str, &[u64]) -> Option<Format>) -> Result<Vec<Entry>, Error> {
    use std::io::Write;
    let mut entries = Vec::new();
    let mut off = 0u64;
    let dtmp = path.with_extension("data.tmp");
    {
        let mut df = std::io::BufWriter::new(std::fs::File::create(&dtmp)?);
        for (i, (name, shape)) in specs.iter().enumerate() {
            let Some(f) = rule(name, shape) else { continue };
            let v = fetch(i)?;
            let n: u64 = shape.iter().product();
            if n as usize != v.len() { return Err(Error::Blob(format!("{name}: shape {shape:?} but {} values", v.len()))); }
            let (bytes, so) = pack_bytes(f, shape, &v)?;
            drop(v);
            entries.push(Entry { name: name.clone(), format: f, shape: shape.clone(), offset: off, len: bytes.len() as u64, scale_offset: so, hash: *blake3::hash(&bytes).as_bytes() });
            let padded = (bytes.len() as u64).div_ceil(ALIGN) * ALIGN;
            df.write_all(&bytes)?;
            df.write_all(&vec![0u8; (padded - bytes.len() as u64) as usize])?;
            off += padded;
        }
        df.flush()?;
    }
    let index = serde_json::Value::Array(entries.iter().map(|e| serde_json::json!({
        "name": e.name, "format": e.format.tag(), "shape": e.shape, "offset": e.offset, "len": e.len,
        "scale_offset": e.scale_offset, "hash": blake3::Hash::from(e.hash).to_hex().to_string(),
    })).collect());
    let ib = serde_json::to_vec(&index).map_err(|e| Error::Blob(e.to_string()))?;
    let mut head = Vec::new();
    head.extend_from_slice(MAGIC);
    head.extend_from_slice(&PACK_REV.to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    head.extend_from_slice(&(ib.len() as u64).to_le_bytes());
    head.extend_from_slice(blake3::hash(&ib).as_bytes());
    head.extend_from_slice(&ib);
    let data_start = (head.len() as u64).div_ceil(ALIGN) * ALIGN;
    head.resize(data_start as usize, 0);
    let tmp = path.with_extension("tmp");
    {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(&head)?;
        std::io::copy(&mut std::fs::File::open(&dtmp)?, &mut f)?;
        f.flush()?;
    }
    std::fs::remove_file(&dtmp)?;
    std::fs::rename(&tmp, path)?;
    Ok(entries)
}

/// `write` one tensor at a time: each tensor's bytes go to a side file as it is added (peak memory one
/// tensor, not the checkpoint); `finish` writes the same layout `write` does (index, then the data).
pub struct StreamWriter { path: std::path::PathBuf, data: std::io::BufWriter<std::fs::File>, data_path: std::path::PathBuf, entries: Vec<Entry>, off: u64 }

impl StreamWriter {
    pub fn new(path: &Path) -> Result<StreamWriter, Error> {
        let data_path = path.with_extension("data.tmp");
        Ok(StreamWriter { path: path.to_path_buf(), data: std::io::BufWriter::new(std::fs::File::create(&data_path)?), data_path, entries: Vec::new(), off: 0 })
    }
    pub fn add(&mut self, name: &str, shape: &[u64], v: &[f32], f: Format) -> Result<(), Error> {
        use std::io::Write;
        let n: u64 = shape.iter().product();
        if n as usize != v.len() { return Err(Error::Blob(format!("{name}: shape {shape:?} but {} values", v.len()))); }
        let (bytes, so) = pack_bytes(f, shape, v)?;
        self.entries.push(Entry { name: name.to_string(), format: f, shape: shape.to_vec(), offset: self.off, len: bytes.len() as u64, scale_offset: so, hash: *blake3::hash(&bytes).as_bytes() });
        self.data.write_all(&bytes)?;
        let pad = (bytes.len() as u64).div_ceil(ALIGN) * ALIGN - bytes.len() as u64;
        self.data.write_all(&vec![0u8; pad as usize])?;
        self.off += bytes.len() as u64 + pad;
        Ok(())
    }
    pub fn finish(mut self) -> Result<Vec<Entry>, Error> {
        use std::io::Write;
        self.data.flush()?;
        drop(self.data);
        let index = serde_json::Value::Array(self.entries.iter().map(|e| serde_json::json!({
            "name": e.name, "format": e.format.tag(), "shape": e.shape, "offset": e.offset, "len": e.len,
            "scale_offset": e.scale_offset, "hash": blake3::Hash::from(e.hash).to_hex().to_string(),
        })).collect());
        let ib = serde_json::to_vec(&index).map_err(|e| Error::Blob(e.to_string()))?;
        let mut head = Vec::new();
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&PACK_REV.to_le_bytes());
        head.extend_from_slice(&0u32.to_le_bytes());
        head.extend_from_slice(&(ib.len() as u64).to_le_bytes());
        head.extend_from_slice(blake3::hash(&ib).as_bytes());
        head.extend_from_slice(&ib);
        let data_start = (head.len() as u64).div_ceil(ALIGN) * ALIGN;
        head.resize(data_start as usize, 0);
        let tmp = self.path.with_extension("tmp");
        {
            let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            f.write_all(&head)?;
            std::io::copy(&mut std::fs::File::open(&self.data_path)?, &mut f)?;
            f.flush()?;
        }
        std::fs::remove_file(&self.data_path)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(self.entries)
    }
}

/// An opened blob (mmap). Entries are verified against their hashes on demand.
pub struct Blob {
    map: memmap2::Mmap,
    data_start: u64,
    pub pack_rev: u32,
    pub entries: BTreeMap<String, Entry>,
    /// blake3 of the index: identifies the blob's contents (it holds every entry's hash).
    pub index_hash: [u8; 32],
}

impl Blob {
    pub fn open(path: &Path) -> Result<Blob, Error> {
        let file = std::fs::File::open(path)?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        if map.len() < 56 || &map[..8] != MAGIC { return Err(Error::Blob(format!("{}: not a weight blob", path.display()))); }
        let pack_rev = u32::from_le_bytes(map[8..12].try_into().unwrap());
        if pack_rev != PACK_REV { return Err(Error::Blob(format!("pack rev {pack_rev}, runtime expects {PACK_REV}: repack"))); }
        let il = u64::from_le_bytes(map[16..24].try_into().unwrap()) as usize;
        let ih: [u8; 32] = map[24..56].try_into().unwrap();
        let ib = map.get(56..56 + il).ok_or_else(|| Error::Blob("truncated index".into()))?;
        if blake3::hash(ib).as_bytes() != &ih { return Err(Error::Blob("index hash mismatch".into())); }
        let idx: serde_json::Value = serde_json::from_slice(ib).map_err(|e| Error::Blob(e.to_string()))?;
        let data_start = ((56 + il) as u64).div_ceil(ALIGN) * ALIGN;
        let mut entries = BTreeMap::new();
        for e in idx.as_array().ok_or_else(|| Error::Blob("index not an array".into()))? {
            let g = |k: &str| e.get(k).ok_or_else(|| Error::Blob(format!("index entry lacks {k}")));
            let hash_hex = g("hash")?.as_str().unwrap_or_default();
            let hash = blake3::Hash::from_hex(hash_hex).map_err(|e| Error::Blob(e.to_string()))?;
            let ent = Entry {
                name: g("name")?.as_str().unwrap_or_default().to_string(),
                format: Format::from_tag(g("format")?.as_str().unwrap_or_default()).ok_or_else(|| Error::Blob("bad format".into()))?,
                shape: g("shape")?.as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default(),
                offset: g("offset")?.as_u64().unwrap_or(0),
                len: g("len")?.as_u64().unwrap_or(0),
                scale_offset: g("scale_offset")?.as_u64().unwrap_or(0),
                hash: *hash.as_bytes(),
            };
            if data_start + ent.offset + ent.len > map.len() as u64 { return Err(Error::Blob(format!("{}: entry past end of file", ent.name))); }
            entries.insert(ent.name.clone(), ent);
        }
        Ok(Blob { map, data_start, pack_rev, entries, index_hash: ih })
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8], Error> {
        let e = self.entries.get(name).ok_or_else(|| Error::Blob(format!("no entry {name}")))?;
        let s = (self.data_start + e.offset) as usize;
        Ok(&self.map[s..s + e.len as usize])
    }

    /// Check every entry's bytes against the index (the `verify` command; loads skip it).
    pub fn verify(&self) -> Result<(), Error> {
        for (n, e) in &self.entries {
            if blake3::hash(self.bytes(n)?).as_bytes() != &e.hash { return Err(Error::Blob(format!("{n}: data hash mismatch"))); }
        }
        Ok(())
    }

    /// Copy an entry into a fresh device buffer.
    pub fn upload(&self, dev: &mut Device, name: &str, residence: Residence) -> Result<Buffer, Error> {
        let b = self.bytes(name)?;
        let buf = dev.alloc(residence, b.len() as u64)?;
        dev.upload(&buf, 0, b)?;
        Ok(buf)
    }
}
