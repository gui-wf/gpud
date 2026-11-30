//! T7: device facts, subgroup readback, validation and synchronization validation, and the mutation
//! control that proves sync validation is live (a program recorded without barriers must be flagged).
mod common;
use common::*;
use spirivia_infer::ops;
use spirivia_infer::plan::{Builder, Kind};
use spirivia_infer::vk::*;

#[test]
fn device_facts_and_probe_copy() {
    let mut dev = open();
    let f = dev.facts().clone();
    eprintln!("{f:#?}");
    assert!(f.global_priority_low, "compute queue must be at LOW global priority");
    assert!(f.coopmat_f16);
    let n4 = 1024u32;
    let mut b = Builder::new();
    let src = b.tensor("src", Kind::Input, n4 as u64 * 16);
    let mid = b.tensor("mid", Kind::Intermediate, n4 as u64 * 16);
    let dst = b.tensor("dst", Kind::Output, n4 as u64 * 16);
    let fill = b.tensor("fill", Kind::Output, n4 as u64 * 16);
    ops::forced::probe(&mut b, "copy1", ProbeSpec { MODE: 1 }, n4, 4, Some(src), mid, 0).unwrap();
    ops::forced::probe(&mut b, "copy2", ProbeSpec { MODE: 1 }, n4, 4, Some(mid), dst, 0).unwrap();
    ops::forced::probe(&mut b, "fill", ProbeSpec { MODE: 2 }, n4, 4, None, fill, 0xdeadbeef).unwrap();
    let data: Vec<u32> = (0..n4 * 4).map(|i| i.wrapping_mul(2654435761)).collect();
    let (p, _) = build_run(&mut dev, b, |d, p| p.write(d, src, 0, &u32s(&data)).unwrap());
    assert_eq!(p.barriers, 1, "one barrier: copy2 reads what copy1 wrote");
    assert_eq!(as_u32(&p.read(&mut dev, dst, 0, n4 as u64 * 16).unwrap()), data);
    assert!(as_u32(&p.read(&mut dev, fill, 0, n4 as u64 * 16).unwrap()).iter().all(|&x| x == 0xdeadbeef));
    for pl in p.pipelines() { assert!(pl.subgroup == 32 || pl.subgroup == 64, "subgroup {}", pl.subgroup); }
    p.free(&mut dev);
    assert_no_validation_messages(&dev);
}

/// Mutation control: the same dependent copies without the barrier must raise a sync hazard.
#[test]
fn sync_validation_catches_a_missing_barrier() {
    let mut dev = open();
    let n4 = 1024u32;
    let mut b = Builder::new();
    b.omit_barriers_for_test = true;
    let src = b.tensor("src", Kind::Input, n4 as u64 * 16);
    let mid = b.tensor("mid", Kind::Intermediate, n4 as u64 * 16);
    let dst = b.tensor("dst", Kind::Output, n4 as u64 * 16);
    ops::forced::probe(&mut b, "copy1", ProbeSpec { MODE: 1 }, n4, 4, Some(src), mid, 0).unwrap();
    ops::forced::probe(&mut b, "copy2", ProbeSpec { MODE: 1 }, n4, 4, Some(mid), dst, 0).unwrap();
    let mut prog = b.finish(&mut dev).unwrap();
    // calibration packs both small ops into one slice: the hazard is then inside one command buffer
    prog.calibrate(&mut dev, 50.0).unwrap();
    assert_eq!(prog.slices.len(), 1);
    let _ = prog.run(&mut dev);
    let m = dev.take_messages();
    prog.free(&mut dev);
    assert!(m.iter().any(|s| s.contains("READ_AFTER_WRITE hazard")), "expected a sync hazard, got {m:?}");
}
