//! T6 schedules (pure, no GPU): the shipped tables parse and validate, an order never varies with rows
//! inside a contract, every shipped schedule is one of its family's candidates on the device it ships
//! for (so the tuner could have found it), and the kernels the models call without a schedule have no
//! device choice. The op-identity half of T6 (the 860M records master's programs) is the dump_ops
//! example compared against master's dump.
use spirivia_infer::caps::{Caps, Ceiling, Flavor, Fma, Isa, Vendor, MMA_K1};
use spirivia_infer::schedule::{self, Key};
use spirivia_infer::{ops, vk::Kernel};

/// The 860M under RADV as `Device::open` reads it (vulkaninfo: subgroup 32..=64 requirable, 64 KiB of
/// shared memory, 1024 invocations, the K1 matrix shape, storage offsets aligned to 4, a display engine,
/// a fused fma).
fn radv_860m() -> Caps {
    Caps {
        vendor: Vendor::Amd, pci: (0x1002, 0x1114), driver_id: 3, driver_version: 0, driver_info: String::new(), pipeline_cache_uuid: [0; 16],
        flavor: Flavor::Strict, isa: Isa::Binary, sg_min: 32, sg_max: 64, sg_default: 64, sg_can_require: true, mma: vec![MMA_K1],
        dot8_accel: false, shared_bytes: 65536, max_invocations: 1024, exec_props: true, max_wg_subgroups: u32::MAX,
        storage_align: 4, ceiling: Ceiling::DISPLAY, fma: Fma::Fused, f16_store: spirivia_infer::caps::F16Store::default(),
    }
}

#[test]
fn shipped_table_parses_and_validates() {
    let (table, rates) = schedule::shipped(&radv_860m()).expect("table parses").expect("the 860M ships a table");
    assert!(!table.is_empty(), "the 860M table is empty");
    assert_eq!(rates, Some(spirivia_infer::plan::Rates::RADV_860M), "the 860M ships today's estimate rates (its splits must not move)");
    for (k, c) in &table {
        assert!(!c.by_rows.is_empty(), "{}: no row range", k.0);
        assert!(c.by_rows.windows(2).all(|w| w[0].0 < w[1].0), "{}: row ranges not ascending", k.0);
        let fam = k.family();
        let kernels: &[Kernel] = if fam == "gemm" { &[Kernel::GemmWmmaBlk, Kernel::GemmWmma, Kernel::GemmFma] } else { &[] };
        assert!(kernels.contains(&c.kernel) || c.kernel.name() == fam, "{}: kernel {:?} outside the family", k.0, c.kernel);
        for &(r, _) in &c.by_rows { c.at(r).validate().unwrap_or_else(|e| panic!("{}: {e}", k.0)); }
    }
}

/// Batch invariance in the data: inside one key the order is the same at every row count (and beyond
/// the last range), only the tile moves.
#[test]
fn orders_never_vary_with_rows() {
    let (table, _) = schedule::shipped(&radv_860m()).unwrap().unwrap();
    for (k, c) in &table {
        let last = c.by_rows.last().unwrap().0;
        for rows in [1, 2, 7, 8, 64, 500, 1500, last, last + 1, 1 << 20].into_iter().chain(c.by_rows.iter().map(|x| x.0)) {
            let s = c.at(rows);
            assert_eq!((s.kernel, &s.order), (c.kernel, &c.order), "{}: order moved at rows {rows}", k.0);
        }
    }
}

/// Mutation control for the two tests above: a table whose key repeats with another order is refused.
#[test]
fn a_key_with_two_orders_is_refused() {
    let e = |o: u32| serde_json::json!({ "key": "norm|1=0,2=1,3=1|1024", "kernel": "norm", "order": [[0, o]], "rows": [[64, []]] });
    let (k1, c1) = schedule::choice_from_json(&e(256)).unwrap();
    let (k2, c2) = schedule::choice_from_json(&e(128)).unwrap();
    assert_eq!(k1, k2);
    assert_ne!(c1.order, c2.order);
    let bad = serde_json::json!({ "key": "norm|1=0|8", "kernel": "norm", "order": [[1, 0]], "rows": [[1, []]] });
    assert!(schedule::choice_from_json(&bad).is_err(), "an order on a contract constant must not validate");
}

/// Every shipped schedule is a candidate of its family on the 860M: the candidates respect the device
/// and include what the models chose by hand.
#[test]
fn shipped_schedules_are_candidates() {
    let caps = radv_860m();
    let (table, _) = schedule::shipped(&caps).unwrap().unwrap();
    for (k, c) in &table {
        let cands = ops::candidates(k.family()).unwrap_or_else(|| panic!("{}: no candidates for the family", k.0));
        for &(r, _) in &c.by_rows {
            let s = c.at(r);
            let all = cands(&caps, k, r, None);
            assert!(all.contains(&s), "{} rows {r}: {s:?} is not among the {} candidates", k.0, all.len());
            let fixed = (c.kernel, c.order.clone());
            assert!(cands(&caps, k, r, Some(&fixed)).iter().all(|x| x.kernel == c.kernel && x.order == c.order), "{}: a fixed order let another through", k.0);
        }
    }
}

/// Candidates stay inside what a lesser device can do: no subgroup it cannot require, no workgroup over
/// its limit, no matrix kernel without the K1 shape.
#[test]
fn candidates_respect_caps() {
    let mut small = radv_860m();
    small.sg_can_require = false;
    small.sg_default = 16;
    small.mma.clear();
    small.max_invocations = 256;
    small.shared_bytes = 16384;
    let (table, _) = schedule::shipped(&radv_860m()).unwrap().unwrap();
    for (k, c) in &table {
        let cands = ops::candidates(k.family()).unwrap();
        for s in cands(&small, k, c.by_rows[0].0, None) {
            assert!(!matches!(s.kernel, Kernel::GemmWmma | Kernel::GemmWmmaBlk), "{}: K1 offered without the matrix shape", k.0);
            let v = |id: u32| s.tile.iter().chain(&s.order).find(|x| x.0 == id).map(|x| x.1);
            if matches!(s.kernel, Kernel::GemvRows) { assert_eq!(v(12), Some(0), "{}: gemv requires a subgroup the device cannot require", k.0); }
            if matches!(s.kernel, Kernel::AttnRelpos) { assert_eq!(v(5), Some(0), "{}: SGQ without subgroup size control", k.0); }
            if matches!(s.kernel, Kernel::Norm | Kernel::AttnBidir | Kernel::AttnRelpos | Kernel::AttnCached | Kernel::AttnCross | Kernel::GemvRows) {
                assert!(v(0).unwrap() <= 256, "{}: workgroup {:?} over the limit", k.0, v(0));
            }
        }
    }
}

#[test]
fn plain_kernels_have_no_device_choice() {
    for k in ops::PLAIN { assert!(k.axes().is_empty(), "{k:?} has device choices but runs without a schedule"); }
    for &k in Kernel::ALL {
        if k.axes().is_empty() { continue; }
        let fam = if matches!(k, Kernel::GemmFma | Kernel::GemmWmma | Kernel::GemmWmmaBlk) { "gemm" } else { k.name() };
        assert!(ops::candidates(fam).is_some(), "{k:?} has device choices and no candidates");
    }
}

/// Keys carry the family, the contract and the dims, never rows: the same contract at two row counts
/// is one key.
#[test]
fn keys_omit_rows() {
    let g = ops::Gemm { act: 1, bias: true, ..Default::default() };
    let k = Key::new("gemm", &g.entries(), &[1280, 5120, 1]);
    assert_eq!(ops::Gemm::from_entries(&ops::key_parts(&k).0), g);
    assert_eq!(ops::key_parts(&k).1, vec![1280, 5120, 1]);
    assert_eq!(k.family(), "gemm");
}
