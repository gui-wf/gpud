//! Reader for `torch.save` zip checkpoints (a PyTorch Lightning `.ckpt`/`.bin`): the zip directory, a
//! pickle VM that builds an inert value tree (globals and calls are recorded, never resolved or run), and
//! the f32 tensors of one dict in it (`state_dict`). Only what the packers need: float32 storages, any
//! contiguous size and storage offset.

use crate::Error;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

fn bad(m: impl Into<String>) -> Error { Error::Blob(format!("torch checkpoint: {}", m.into())) }

fn u16le(b: &[u8], i: usize) -> Result<u16, Error> { b.get(i..i + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| bad("truncated")) }
fn u32le(b: &[u8], i: usize) -> Result<u32, Error> { b.get(i..i + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])).ok_or_else(|| bad("truncated")) }

/// The zip's members, by name: (data offset, size). Stored members only (torch.save writes them so).
pub fn members(z: &[u8]) -> Result<BTreeMap<String, (usize, usize)>, Error> {
    let eocd = (0..z.len().saturating_sub(21)).rev().take(1 << 17).find(|&i| z[i..i + 4] == [0x50, 0x4b, 0x05, 0x06]).ok_or_else(|| bad("no zip end record"))?;
    let (mut n, mut off) = (u16le(z, eocd + 10)? as u64, u32le(z, eocd + 16)? as u64);
    if n == 0xffff || off == 0xffff_ffff {
        // zip64: the locator sits just before the end record
        let loc = eocd.checked_sub(20).ok_or_else(|| bad("zip64 locator"))?;
        if z[loc..loc + 4] != [0x50, 0x4b, 0x06, 0x07] { return Err(bad("zip64 locator")); }
        let e64 = u64::from_le_bytes(z[loc + 8..loc + 16].try_into().unwrap()) as usize;
        n = u64::from_le_bytes(z.get(e64 + 32..e64 + 40).ok_or_else(|| bad("zip64 record"))?.try_into().unwrap());
        off = u64::from_le_bytes(z.get(e64 + 48..e64 + 56).ok_or_else(|| bad("zip64 record"))?.try_into().unwrap());
    }
    let mut out = BTreeMap::new();
    let mut p = off as usize;
    for _ in 0..n {
        if u32le(z, p)? != 0x0201_4b50 { return Err(bad("central directory")); }
        let method = u16le(z, p + 10)?;
        let mut csize = u32le(z, p + 20)? as u64;
        let mut usize_ = u32le(z, p + 24)? as u64;
        let (nl, xl, cl) = (u16le(z, p + 28)? as usize, u16le(z, p + 30)? as usize, u16le(z, p + 32)? as usize);
        let mut lho = u32le(z, p + 42)? as u64;
        let name = String::from_utf8_lossy(z.get(p + 46..p + 46 + nl).ok_or_else(|| bad("name"))?).into_owned();
        // zip64 extra field: the 0xffffffff fields in order (uncompressed, compressed, offset)
        let mut x = p + 46 + nl;
        let xe = x + xl;
        while x + 4 <= xe {
            let (id, sz) = (u16le(z, x)?, u16le(z, x + 2)? as usize);
            if id == 1 {
                let mut q = x + 4;
                let mut rd = |v: &mut u64| -> Result<(), Error> { if *v == 0xffff_ffff { *v = u64::from_le_bytes(z.get(q..q + 8).ok_or_else(|| bad("zip64 extra"))?.try_into().unwrap()); q += 8; } Ok(()) };
                rd(&mut usize_)?; rd(&mut csize)?; rd(&mut lho)?;
            }
            x += 4 + sz;
        }
        if method != 0 || csize != usize_ { return Err(bad(format!("{name}: compressed member (method {method})"))); }
        let l = lho as usize;
        if u32le(z, l)? != 0x0403_4b50 { return Err(bad(format!("{name}: local header"))); }
        let data = l + 30 + u16le(z, l + 26)? as usize + u16le(z, l + 28)? as usize;
        if data + csize as usize > z.len() { return Err(bad(format!("{name}: past the end"))); }
        out.insert(name, (data, csize as usize));
        p += 46 + nl + xl + cl;
    }
    Ok(out)
}

/// A pickled value. Globals and calls stay symbolic: nothing is imported or executed.
#[derive(Clone, Debug)]
pub enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Rc<RefCell<Vec<Val>>>),
    Tuple(Vec<Val>),
    Dict(Rc<RefCell<Vec<(Val, Val)>>>),
    Global(String),
    /// callable(args), from REDUCE / NEWOBJ; BUILD state is dropped
    Call(Box<Val>, Vec<Val>),
    /// BINPERSID's id (torch: ("storage", storage type, key, location, numel))
    Pers(Box<Val>),
    Mark,
}

impl Val {
    pub fn as_str(&self) -> Option<&str> { if let Val::Str(s) = self { Some(s) } else { None } }
    pub fn as_int(&self) -> Option<i64> { if let Val::Int(i) = self { Some(*i) } else { None } }
    fn items(&self) -> Option<Vec<Val>> { match self { Val::Tuple(v) => Some(v.clone()), Val::List(v) => Some(v.borrow().clone()), _ => None } }
    /// A dict entry by string key.
    pub fn get(&self, key: &str) -> Option<Val> {
        if let Val::Dict(d) = self { d.borrow().iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v.clone()) } else { None }
    }
}

/// Run the pickle program in `b` (protocol <= 5, no out-of-band buffers).
pub fn unpickle(b: &[u8]) -> Result<Val, Error> {
    let mut st: Vec<Val> = Vec::new();
    let mut memo: BTreeMap<u64, Val> = BTreeMap::new();
    let mut i = 0usize;
    let take = |i: &mut usize, n: usize| -> Result<&[u8], Error> { let s = b.get(*i..*i + n).ok_or_else(|| bad("pickle truncated"))?; *i += n; Ok(s) };
    let pop = |st: &mut Vec<Val>| st.pop().ok_or_else(|| bad("pickle stack underflow"));
    let mark = |st: &mut Vec<Val>| -> Result<Vec<Val>, Error> {
        let m = st.iter().rposition(|v| matches!(v, Val::Mark)).ok_or_else(|| bad("pickle: no mark"))?;
        let items = st.split_off(m + 1);
        st.pop();
        Ok(items)
    };
    let line = |i: &mut usize| -> Result<String, Error> {
        let e = b[*i..].iter().position(|&c| c == b'\n').ok_or_else(|| bad("pickle line"))?;
        let s = String::from_utf8_lossy(&b[*i..*i + e]).into_owned();
        *i += e + 1;
        Ok(s)
    };
    loop {
        let op = *b.get(i).ok_or_else(|| bad("pickle without STOP"))?;
        i += 1;
        match op {
            0x80 => { take(&mut i, 1)?; }
            0x95 => { take(&mut i, 8)?; }
            b'.' => return pop(&mut st),
            b'(' => st.push(Val::Mark),
            b'}' => st.push(Val::Dict(Rc::new(RefCell::new(Vec::new())))),
            b']' => st.push(Val::List(Rc::new(RefCell::new(Vec::new())))),
            b')' => st.push(Val::Tuple(Vec::new())),
            0x8f => st.push(Val::List(Rc::new(RefCell::new(Vec::new())))),
            b'N' => st.push(Val::None),
            0x88 => st.push(Val::Bool(true)),
            0x89 => st.push(Val::Bool(false)),
            b'J' => { let v = i32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()); st.push(Val::Int(v as i64)); }
            b'K' => { let v = take(&mut i, 1)?[0]; st.push(Val::Int(v as i64)); }
            b'M' => { let v = u16::from_le_bytes(take(&mut i, 2)?.try_into().unwrap()); st.push(Val::Int(v as i64)); }
            0x8a => {
                let n = take(&mut i, 1)?[0] as usize;
                let d = take(&mut i, n)?;
                if n > 8 { return Err(bad("LONG1 wider than 64 bits")); }
                let mut v: i64 = 0;
                for (k, byte) in d.iter().enumerate() { v |= (*byte as i64) << (8 * k); }
                if n > 0 && n < 8 && d[n - 1] & 0x80 != 0 { v -= 1i64 << (8 * n); }
                st.push(Val::Int(v));
            }
            b'G' => { let v = f64::from_be_bytes(take(&mut i, 8)?.try_into().unwrap()); st.push(Val::Float(v)); }
            b'I' => { let s = line(&mut i)?; st.push(match s.as_str() { "00" => Val::Bool(false), "01" => Val::Bool(true), _ => Val::Int(s.parse().map_err(|_| bad("INT"))?) }); }
            b'L' => { let s = line(&mut i)?; st.push(Val::Int(s.trim_end_matches('L').parse().map_err(|_| bad("LONG"))?)); }
            b'F' => { let s = line(&mut i)?; st.push(Val::Float(s.parse().map_err(|_| bad("FLOAT"))?)); }
            0x8c => { let n = take(&mut i, 1)?[0] as usize; st.push(Val::Str(String::from_utf8_lossy(take(&mut i, n)?).into_owned())); }
            b'X' => { let n = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as usize; st.push(Val::Str(String::from_utf8_lossy(take(&mut i, n)?).into_owned())); }
            0x8d => { let n = u64::from_le_bytes(take(&mut i, 8)?.try_into().unwrap()) as usize; st.push(Val::Str(String::from_utf8_lossy(take(&mut i, n)?).into_owned())); }
            b'U' => { let n = take(&mut i, 1)?[0] as usize; st.push(Val::Str(String::from_utf8_lossy(take(&mut i, n)?).into_owned())); }
            b'T' => { let n = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as usize; st.push(Val::Str(String::from_utf8_lossy(take(&mut i, n)?).into_owned())); }
            b'C' => { let n = take(&mut i, 1)?[0] as usize; st.push(Val::Bytes(take(&mut i, n)?.to_vec())); }
            b'B' => { let n = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as usize; st.push(Val::Bytes(take(&mut i, n)?.to_vec())); }
            0x8e | 0x96 => { let n = u64::from_le_bytes(take(&mut i, 8)?.try_into().unwrap()) as usize; st.push(Val::Bytes(take(&mut i, n)?.to_vec())); }
            b'q' => { let k = take(&mut i, 1)?[0] as u64; memo.insert(k, st.last().cloned().ok_or_else(|| bad("BINPUT"))?); }
            b'r' => { let k = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as u64; memo.insert(k, st.last().cloned().ok_or_else(|| bad("LONG_BINPUT"))?); }
            0x94 => { let k = memo.len() as u64; memo.insert(k, st.last().cloned().ok_or_else(|| bad("MEMOIZE"))?); }
            b'h' => { let k = take(&mut i, 1)?[0] as u64; st.push(memo.get(&k).cloned().ok_or_else(|| bad("BINGET"))?); }
            b'j' => { let k = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as u64; st.push(memo.get(&k).cloned().ok_or_else(|| bad("LONG_BINGET"))?); }
            b'0' => { pop(&mut st)?; }
            b'1' => { mark(&mut st)?; }
            b'2' => { let v = st.last().cloned().ok_or_else(|| bad("DUP"))?; st.push(v); }
            b't' => { let v = mark(&mut st)?; st.push(Val::Tuple(v)); }
            0x85 => { let a = pop(&mut st)?; st.push(Val::Tuple(vec![a])); }
            0x86 => { let b2 = pop(&mut st)?; let a = pop(&mut st)?; st.push(Val::Tuple(vec![a, b2])); }
            0x87 => { let c = pop(&mut st)?; let b2 = pop(&mut st)?; let a = pop(&mut st)?; st.push(Val::Tuple(vec![a, b2, c])); }
            b'l' => { let v = mark(&mut st)?; st.push(Val::List(Rc::new(RefCell::new(v)))); }
            0x91 => { let v = mark(&mut st)?; st.push(Val::List(Rc::new(RefCell::new(v)))); }
            b'd' => {
                let v = mark(&mut st)?;
                st.push(Val::Dict(Rc::new(RefCell::new(v.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].clone(), c[1].clone())).collect()))));
            }
            b'a' => { let v = pop(&mut st)?; match st.last() { Some(Val::List(l)) => l.borrow_mut().push(v), _ => return Err(bad("APPEND")) } }
            b'e' | 0x90 => { let v = mark(&mut st)?; match st.last() { Some(Val::List(l)) => l.borrow_mut().extend(v), _ => return Err(bad("APPENDS")) } }
            b's' => { let v = pop(&mut st)?; let k = pop(&mut st)?; match st.last() { Some(Val::Dict(d)) => d.borrow_mut().push((k, v)), _ => return Err(bad("SETITEM")) } }
            b'u' => {
                let v = mark(&mut st)?;
                match st.last() { Some(Val::Dict(d)) => d.borrow_mut().extend(v.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].clone(), c[1].clone()))), _ => return Err(bad("SETITEMS")) }
            }
            b'c' => { let m = line(&mut i)?; let n = line(&mut i)?; st.push(Val::Global(format!("{m}.{n}"))); }
            0x93 => { let n = pop(&mut st)?; let m = pop(&mut st)?; st.push(Val::Global(format!("{}.{}", m.as_str().unwrap_or("?"), n.as_str().unwrap_or("?")))); }
            b'R' | 0x81 => {
                let a = pop(&mut st)?;
                let f = pop(&mut st)?;
                // an (ordered) dict is built empty and filled by SETITEMS: keep it a dict
                let dict = matches!(&f, Val::Global(g) if g == "collections.OrderedDict" || g == "builtins.dict") && a.items().is_some_and(|v| v.is_empty());
                st.push(if dict { Val::Dict(Rc::new(RefCell::new(Vec::new()))) } else { Val::Call(Box::new(f), a.items().unwrap_or_default()) });
            }
            0x92 => { let _kw = pop(&mut st)?; let a = pop(&mut st)?; let f = pop(&mut st)?; st.push(Val::Call(Box::new(f), a.items().unwrap_or_default())); }
            b'b' => { pop(&mut st)?; }
            b'Q' => { let id = pop(&mut st)?; st.push(Val::Pers(Box::new(id))); }
            o => return Err(bad(format!("pickle opcode 0x{o:02x} at {}", i - 1))),
        }
    }
}

/// A float32 tensor of the checkpoint: shape and values (row-major).
#[derive(Clone, Debug)]
pub struct Tensor { pub shape: Vec<u64>, pub data: Vec<f32> }

/// The float32 tensors of the dict at `key` of the checkpoint's top-level dict (`state_dict`).
pub fn state_dict(path: &std::path::Path, key: &str) -> Result<BTreeMap<String, Tensor>, Error> {
    load(path, Some(key))
}

/// The float32 tensors of a checkpoint that is itself the state dict (torchaudio's bundles).
pub fn state_dict_top(path: &std::path::Path) -> Result<BTreeMap<String, Tensor>, Error> {
    load(path, None)
}

fn load(path: &std::path::Path, key: Option<&str>) -> Result<BTreeMap<String, Tensor>, Error> {
    let file = std::fs::File::open(path)?;
    let z = unsafe { memmap2::Mmap::map(&file)? };
    let mem = members(&z)?;
    let (pkl, &(po, pl)) = mem.iter().find(|(n, _)| n.ends_with("/data.pkl") || n.as_str() == "data.pkl").ok_or_else(|| bad("no data.pkl"))?;
    let prefix = &pkl[..pkl.len() - "data.pkl".len()];
    let top = unpickle(&z[po..po + pl])?;
    let (sd, key) = match key { Some(k) => (top.get(k).ok_or_else(|| bad(format!("no {k}")))?, k), None => (top, "the top level") };
    let Val::Dict(d) = sd else { return Err(bad(format!("{key} is not a dict"))) };
    let mut out = BTreeMap::new();
    for (k, v) in d.borrow().iter() {
        let name = k.as_str().ok_or_else(|| bad("non-string key"))?.to_string();
        let Val::Call(f, args) = v else { return Err(bad(format!("{name}: not a tensor"))) };
        if !matches!(f.as_ref(), Val::Global(g) if g == "torch._utils._rebuild_tensor_v2") { return Err(bad(format!("{name}: rebuilt by {f:?}"))); }
        let Some(Val::Pers(id)) = args.first() else { return Err(bad(format!("{name}: no storage"))) };
        let id = id.items().ok_or_else(|| bad(format!("{name}: storage id")))?;
        let (ty, skey) = (id.get(1).cloned(), id.get(2).and_then(Val::as_str).ok_or_else(|| bad(format!("{name}: storage key")))?.to_string());
        if !matches!(&ty, Some(Val::Global(g)) if g == "torch.FloatStorage") { return Err(bad(format!("{name}: storage {ty:?}, need torch.FloatStorage"))); }
        let off = args.get(1).and_then(Val::as_int).ok_or_else(|| bad(format!("{name}: offset")))? as usize;
        let shape: Vec<u64> = args.get(2).and_then(Val::items).ok_or_else(|| bad(format!("{name}: size")))?.iter().map(|x| x.as_int().unwrap_or(-1) as u64).collect();
        let stride: Vec<i64> = args.get(3).and_then(Val::items).ok_or_else(|| bad(format!("{name}: stride")))?.iter().map(|x| x.as_int().unwrap_or(-1)).collect();
        let mut want = 1i64;
        for (s, st) in shape.iter().zip(&stride).rev() { if *s > 1 && *st != want { return Err(bad(format!("{name}: non-contiguous stride {stride:?}"))); } want *= *s as i64; }
        let n: usize = shape.iter().product::<u64>() as usize;
        let &(so, sl) = mem.get(&format!("{prefix}data/{skey}")).ok_or_else(|| bad(format!("{name}: storage {skey} missing")))?;
        if (off + n) * 4 > sl { return Err(bad(format!("{name}: storage {skey} too short"))); }
        let data = z[so + off * 4..so + (off + n) * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        out.insert(name, Tensor { shape, data });
    }
    Ok(out)
}
