//! A minimal ONNX reader for pack time: the graph's nodes (op type, inputs, outputs, int and float
//! attributes) and its f32 initializers, straight from the protobuf wire format. It reads what a static
//! program needs to check the graph against its own plan and to take the production weights bit for
//! bit; it is not an interpreter.

use crate::Error;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default)]
pub struct Node {
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub ints: BTreeMap<String, Vec<i64>>,
    pub floats: BTreeMap<String, f32>,
}

#[derive(Clone, Debug)]
pub struct Tensor { pub dims: Vec<u64>, pub data: Vec<f32> }

#[derive(Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub init: BTreeMap<String, Tensor>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

fn bad(m: &str) -> Error { Error::Blob(format!("onnx: {m}")) }

struct R<'a> { b: &'a [u8], i: usize }

impl<'a> R<'a> {
    fn varint(&mut self) -> Result<u64, Error> {
        let mut v = 0u64;
        for s in 0..10 {
            let x = *self.b.get(self.i).ok_or_else(|| bad("truncated varint"))?;
            self.i += 1;
            v |= ((x & 0x7f) as u64) << (7 * s);
            if x & 0x80 == 0 { return Ok(v); }
        }
        Err(bad("varint too long"))
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let e = self.i.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| bad("truncated field"))?;
        let s = &self.b[self.i..e];
        self.i = e;
        Ok(s)
    }
    /// Next (field, wire type, payload): varints as their value in `v`, others as bytes.
    fn next(&mut self) -> Result<Option<(u32, u8, u64, &'a [u8])>, Error> {
        if self.i >= self.b.len() { return Ok(None); }
        let key = self.varint()?;
        let (f, wt) = ((key >> 3) as u32, (key & 7) as u8);
        Ok(Some(match wt {
            0 => { let v = self.varint()?; (f, wt, v, &[][..]) }
            1 => (f, wt, 0, self.bytes(8)?),
            2 => { let n = self.varint()? as usize; (f, wt, 0, self.bytes(n)?) }
            5 => (f, wt, 0, self.bytes(4)?),
            _ => return Err(bad("unsupported wire type")),
        }))
    }
}

fn s(b: &[u8]) -> Result<String, Error> { String::from_utf8(b.to_vec()).map_err(|_| bad("non-utf8 string")) }

fn ints(wt: u8, v: u64, b: &[u8], out: &mut Vec<i64>) -> Result<(), Error> {
    if wt == 0 { out.push(v as i64); return Ok(()); }
    let mut r = R { b, i: 0 };
    while r.i < b.len() { out.push(r.varint()? as i64); }
    Ok(())
}

fn tensor(b: &[u8]) -> Result<(String, Option<Tensor>), Error> {
    let mut r = R { b, i: 0 };
    let (mut dims, mut dt, mut name, mut raw, mut fl) = (Vec::new(), 0u64, String::new(), None, Vec::new());
    while let Some((f, wt, v, p)) = r.next()? {
        match f {
            1 => { let mut d = Vec::new(); ints(wt, v, p, &mut d)?; dims.extend(d.into_iter().map(|x| x as u64)); }
            2 => dt = v,
            4 => {
                if wt == 5 { fl.push(f32::from_le_bytes(p.try_into().unwrap())); } else { fl.extend(p.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))); }
            }
            8 => name = s(p)?,
            9 => raw = Some(p),
            _ => {}
        }
    }
    if dt != 1 { return Ok((name, None)); } // only f32 initializers are weights here
    let n: u64 = dims.iter().product();
    let data: Vec<f32> = match raw {
        Some(p) => p.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        None => fl,
    };
    if data.len() as u64 != n { return Err(bad(&format!("{name}: {} values for dims {dims:?}", data.len()))); }
    Ok((name, Some(Tensor { dims, data })))
}

fn node(b: &[u8]) -> Result<Node, Error> {
    let mut r = R { b, i: 0 };
    let mut n = Node::default();
    while let Some((f, _wt, _v, p)) = r.next()? {
        match f {
            1 => n.inputs.push(s(p)?),
            2 => n.outputs.push(s(p)?),
            4 => n.op = s(p)?,
            5 => {
                let mut a = R { b: p, i: 0 };
                let (mut name, mut iv, mut fv) = (String::new(), Vec::new(), None);
                while let Some((af, awt, av, ap)) = a.next()? {
                    match af {
                        1 => name = s(ap)?,
                        2 => fv = Some(f32::from_le_bytes(ap.try_into().map_err(|_| bad("float attr"))?)),
                        3 => iv.push(av as i64),
                        8 => ints(awt, av, ap, &mut iv)?,
                        5 => { if let (_, Some(t)) = tensor(ap)? { if t.data.len() == 1 { fv = Some(t.data[0]); } } }
                        _ => {}
                    }
                }
                if let Some(x) = fv { n.floats.insert(name.clone(), x); }
                if !iv.is_empty() { n.ints.insert(name, iv); }
            }
            _ => {}
        }
    }
    Ok(n)
}

fn value_name(b: &[u8]) -> Result<String, Error> {
    let mut r = R { b, i: 0 };
    while let Some((f, _, _, p)) = r.next()? { if f == 1 { return s(p); } }
    Err(bad("value info without a name"))
}

/// Parse a model file's graph.
pub fn read(bytes: &[u8]) -> Result<Graph, Error> {
    let mut r = R { b: bytes, i: 0 };
    let mut gb = None;
    while let Some((f, _, _, p)) = r.next()? { if f == 7 { gb = Some(p); } }
    let gb = gb.ok_or_else(|| bad("no graph"))?;
    let mut g = Graph::default();
    let mut r = R { b: gb, i: 0 };
    while let Some((f, _, _, p)) = r.next()? {
        match f {
            1 => g.nodes.push(node(p)?),
            5 => { let (name, t) = tensor(p)?; if let Some(t) = t { g.init.insert(name, t); } }
            11 => g.inputs.push(value_name(p)?),
            12 => g.outputs.push(value_name(p)?),
            _ => {}
        }
    }
    Ok(g)
}
