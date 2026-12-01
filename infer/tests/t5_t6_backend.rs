//! T5 (pipeline-binary cache hit equals fresh compile, byte for byte and in results), T6 (key
//! soundness: a spec constant that changes summation order changes Backend; the warm-up battery
//! refuses a digest change under an unchanged Backend), and the weight blob format.
mod common;
use common::*;
use spirivia_infer::backend::Backend;
use spirivia_infer::blob::{self, Format};
use spirivia_infer::probe::{self, Gate};
use spirivia_infer::vk::*;

fn tmpdir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("spirivia-infer-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn battery_is_deterministic_and_gates() {
    let dir = tmpdir("gate");
    let mut dev = open();
    let a = probe::run(&mut dev).unwrap();
    let b = probe::run(&mut dev).unwrap();
    assert_no_validation_messages(&dev);
    drop(dev);
    let mut dev2 = open();
    let c = probe::run(&mut dev2).unwrap();
    assert_no_validation_messages(&dev2);
    eprintln!("battery: {} families, gpu {:.3} ms, max slice {:.3} ms, backend {}", a.families.len(), a.gpu_s * 1e3, a.max_slice_ms, a.backend.stamp());
    // every kernel family is in the battery; the two K1 families only where the device has their shape
    let k1 = dev2.caps().has_k1();
    assert!(a.families.len() >= if k1 { 18 } else { 16 }, "every kernel family is in the battery ({} with K1 {k1})", a.families.len());
    assert_eq!(a.digest, b.digest);
    assert_eq!(a.digest, c.digest, "a fresh device yields the same bits");
    assert_eq!(a.backend, c.backend);
    assert_eq!(probe::gate(&dir, &a).unwrap(), Gate::Recorded);
    assert_eq!(probe::gate(&dir, &c).unwrap(), Gate::Matched);
    // tamper with the record: the same Backend now "computes" different bits -> refuse
    let f = dir.join(format!("{}.probe", a.backend.hex()));
    let txt = std::fs::read_to_string(&f).unwrap().replacen("gemm_fma ", "gemm_fma 0", 1);
    std::fs::write(&f, txt).unwrap();
    assert!(matches!(probe::gate(&dir, &a), Err(spirivia_infer::Error::ProbeMismatch(_))));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn backend_tracks_summation_order_and_nothing_else() {
    let mut dev = open();
    let base = GemmFmaSpec { F16_CVT: 0, GT: 0, TM: 2, TN: 2, PARTS: 1, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, A_F32: false, B_F32: false };
    let p1 = dev.pipeline_for(&base).unwrap();
    let p1b = dev.pipeline_for(&base).unwrap();
    let p2 = dev.pipeline_for(&GemmFmaSpec { F16_CVT: 0, GT: 0, PARTS: 2, ..base }).unwrap();
    let f = dev.facts().clone();
    let k = |p: &Pipeline| Backend::derive(b"w", "f16", "beam5", &[p], &f);
    assert_eq!(k(&p1), k(&p1b));
    assert_ne!(k(&p1), k(&p2), "PARTS changes the summation order: Backend must change");
    // with pipeline binaries the ISA itself differs; without, the driver build stands for it (caps.rs)
    if f.caps.isa == spirivia_infer::caps::Isa::Binary { assert_ne!(p1.binary_hash, p2.binary_hash, "and the ISA differs"); }
    else { assert_eq!(p1.binary_hash, f.caps.driver_build_witness(), "no pipeline binaries: the driver build witness"); }
    assert_ne!(Backend::derive(b"w", "f16", "beam5", &[&p1], &f), Backend::derive(b"w2", "f16", "beam5", &[&p1], &f));
    assert_ne!(Backend::derive(b"w", "f16", "beam5", &[&p1], &f), Backend::derive(b"w", "i8", "beam5", &[&p1], &f));
    assert_ne!(Backend::derive(b"w", "f16", "beam5", &[&p1], &f), Backend::derive(b"w", "f16", "greedy", &[&p1], &f));
    // order of the pipeline list does not matter
    assert_eq!(Backend::derive(b"w", "f16", "", &[&p1, &p2], &f), Backend::derive(b"w", "f16", "", &[&p2, &p1], &f));
    assert_no_validation_messages(&dev);
}

#[test]
fn pipeline_binary_cache_hit_equals_fresh() {
    let dir = tmpdir("bin");
    let mut d1 = open_cached(&dir);
    if d1.caps().isa != spirivia_infer::caps::Isa::Binary {
        eprintln!("SKIP: the device has no VK_KHR_pipeline_binary (Caps.isa {:?}): nothing is cached", d1.caps().isa);
        drop(d1);
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let fresh = probe::run(&mut d1).unwrap();
    // a K1 pipeline where the device has its matrix shape, else the K2 one
    let k1 = d1.caps().has_k1();
    let sg = d1.caps().sg_min.max(32);
    let pipe = |d: &mut Device| if k1 {
        d.pipeline_for(&GemmWmmaSpec { WG_X: 2 * sg, SG: sg, WM: 2, WN: 2, PARTS: 2, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, B_TILED: false })
    } else {
        d.pipeline_for(&GemmFmaSpec { F16_CVT: 0, GT: 0, TM: 2, TN: 2, PARTS: 2, ACT: 0, HAS_BIAS: false, HAS_RES: false, RES_FIRST: false, OUT_F32: true, RES_F32: false, A_F32: false, B_F32: false })
    };
    let pf = pipe(&mut d1).unwrap();
    assert!(!pf.from_cache);
    assert_no_validation_messages(&d1);
    drop(d1);
    let n = std::fs::read_dir(dir.join("binaries")).unwrap().count();
    assert!(n > 10, "binaries persisted ({n})");
    let mut d2 = open_cached(&dir);
    let pc = pipe(&mut d2).unwrap();
    assert!(pc.from_cache, "second open loads the stored binary");
    assert_eq!(pc.binary_hash, pf.binary_hash, "cache-hit binary equals the fresh one byte for byte");
    let cached = probe::run(&mut d2).unwrap();
    assert_eq!(cached.digest, fresh.digest, "results from cached binaries equal fresh ones");
    assert_eq!(cached.backend, fresh.backend);
    assert_no_validation_messages(&d2);
    drop(d2);
    // a corrupted binary file is refused (its checksum fails) and rebuilt, never loaded
    for e in std::fs::read_dir(dir.join("binaries")).unwrap() {
        let p = e.unwrap().path();
        let mut b = std::fs::read(&p).unwrap();
        let i = b.len() / 2;
        b[i] ^= 0xff;
        std::fs::write(&p, b).unwrap();
    }
    let mut d3 = open_cached(&dir);
    let pr = pipe(&mut d3).unwrap();
    assert!(!pr.from_cache);
    assert_eq!(pr.binary_hash, pf.binary_hash);
    assert_no_validation_messages(&d3);
    drop(d3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn weight_blob_roundtrip_verify_and_device_use() {
    let dir = tmpdir("blob");
    let mut r = Rng(9);
    let (n, k) = (40usize, 96usize);
    let w: Vec<f32> = (0..n * k).map(|_| (r.normal() * 0.1) as f32).collect();
    let bias: Vec<f32> = (0..n).map(|_| r.sym(0.5) as f32).collect();
    let tensors = vec![
        ("dec.fc1.weight".to_string(), vec![n as u64, k as u64], w.clone()),
        ("dec.fc1.bias".to_string(), vec![n as u64], bias.clone()),
        ("logits.weight".to_string(), vec![n as u64, k as u64], w.clone()),
        ("skip.me".to_string(), vec![2], vec![1.0, 2.0]),
    ];
    let path = dir.join("model.spwb");
    let rule = |name: &str, shape: &[u64]| -> Option<Format> {
        if name.starts_with("skip") { None } else if shape.len() == 1 { Some(Format::F32) } else if name.starts_with("logits") { Some(Format::I8Rows) } else { Some(Format::F16Tiled) }
    };
    blob::write(&path, &tensors, rule).unwrap();
    let bl = blob::Blob::open(&path).unwrap();
    bl.verify().unwrap();
    assert_eq!(bl.entries.len(), 3);
    assert_eq!(bl.entries["dec.fc1.weight"].offset % 4096, 0);
    let tiled = bl.bytes("dec.fc1.weight").unwrap();
    let want: Vec<u8> = blob::tile16(n, k, &blob::to_f16(&w)).iter().flat_map(|x| x.to_le_bytes()).collect();
    assert_eq!(tiled, &want[..]);
    let i8e = &bl.entries["logits.weight"];
    let (q, s) = blob::quant_i8_rows(n, k, &w);
    let raw = bl.bytes("logits.weight").unwrap();
    assert_eq!(&raw[..n * k], &q.iter().map(|x| *x as u8).collect::<Vec<_>>()[..]);
    assert_eq!(as_f32(&raw[i8e.scale_offset as usize..]), s);
    // content address: depends on checkpoint and options
    let ck = [7u8; 32];
    assert_ne!(blob::address(&ck, "f16"), blob::address(&ck, "i8-logits"));
    // device: upload and read back
    let mut dev = open();
    let buf = bl.upload(&mut dev, "dec.fc1.weight", Residence::Gtt).unwrap();
    assert_eq!(dev.download(&buf, 0, want.len() as u64).unwrap(), want);
    dev.free(buf);
    assert_no_validation_messages(&dev);
    drop(bl);
    // corruption is detected by verify
    let mut bytes = std::fs::read(&path).unwrap();
    let off = 8192 + 5;
    bytes[off] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert!(blob::Blob::open(&path).unwrap().verify().is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
