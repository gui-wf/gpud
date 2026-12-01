//! One list of kernels: the `kernels/` directory. Each `*.comp` is compiled with glslang (Vulkan 1.3,
//! SPIR-V 1.6), patched with float controls (RTE, denorm preserve, signed zero/inf/nan preserve for f16
//! and f32: GLSL cannot attach the capabilities, so they are injected here for every kernel alike),
//! checked with spirv-val, and gets a variant of the generated `Kernel` enum plus typed `<Name>Spec`
//! and `<Name>Push` structs parsed from its `constant_id`, `local_size_x_id` and push-constant lines.
//! The crate rev that enters `Backend` is blake3 over the crate's own sources, so it holds outside git.
use std::{env, fs, path::{Path, PathBuf}, process::Command};

fn camel(s: &str) -> String {
    s.split('_').map(|w| { let mut c = w.chars(); match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() } }).collect()
}

fn words(b: &[u8]) -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// SPIR-V float controls for every kernel alike: RTE rounding and denorm preserve for every float
/// width in the module (f16 included, so f32 -> f16 stores round to nearest even), plus
/// SPV_KHR_float_controls2 `FPFastMathDefault` with no flags for each float type: no contraction,
/// no reassociation, no NaN/Inf/signed-zero assumptions anywhere in the module. Without it the
/// driver may reassociate fma chains: a three-part Cody-Waite reduction was folded back into one
/// f32 pi/2 (sin error 1.4e-6 at x = 50.46, T0 caught it). GLSL `precise` alone did not prevent it.
/// Flavors (one SPIR-V per kernel each, chosen by the device's float controls):
/// 0 Strict (today's: RTE, denorm preserve, FPFastMathDefault none), 1 NoDenorm (Strict without
/// DenormPreserve, for devices that cannot preserve denormals, e.g. lavapipe), 2 Portable (RTE only,
/// glslang's NoContraction decorations kept, for devices without float_controls2).
fn patch_float_controls(spv_in: &[u32], flavor: u32) -> Vec<u32> {
    // NoContraction (decoration 42) is subsumed by FPFastMathDefault and may not coexist with it
    let mut spv: Vec<u32> = spv_in[..5].to_vec();
    let mut j = 5;
    while j < spv_in.len() {
        let n = (spv_in[j] >> 16) as usize;
        if flavor == 2 || !((spv_in[j] & 0xffff) == 71 && spv_in[j + 2] == 42) { spv.extend_from_slice(&spv_in[j..j + n]); }
        j += n;
    }
    let spv = &spv[..];
    let mut caps = Vec::new();
    let mut i = 5;
    let mut entry = None;
    let mut last_cap = 5;
    let mut last_mode = 0;
    let mut floats: Vec<(u32, u32)> = Vec::new(); // (id, width)
    let mut uint32: Option<(u32, usize)> = None; // (id, end position)
    let mut first_type = None;
    while i < spv.len() {
        let op = spv[i] & 0xffff;
        let n = (spv[i] >> 16) as usize;
        match op {
            17 => { caps.push(spv[i + 1]); last_cap = i + n; }
            15 => { entry = Some(spv[i + 2]); last_mode = i + n; }
            16 | 331 => { last_mode = i + n; }
            21 => { if first_type.is_none() { first_type = Some(i); } if spv[i + 2] == 32 && spv[i + 3] == 0 && uint32.is_none() { uint32 = Some((spv[i + 1], i + n)); } }
            22 => { if first_type.is_none() { first_type = Some(i); } floats.push((spv[i + 1], spv[i + 2])); }
            19..=39 => { if first_type.is_none() { first_type = Some(i); } }
            _ => {}
        }
        i += n;
    }
    let entry = entry.expect("no entry point");
    let mut bound = spv[3];
    let mut ins: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut cap_ins = Vec::new();
    let want: &[u32] = match flavor { 0 => &[4464, 4467, 6029], 1 => &[4467, 6029], _ => &[4467] };
    for &c in want { if !caps.contains(&c) { cap_ins.extend([(2 << 16) | 17, c]); } }
    if flavor < 2 {
        // OpExtension "SPV_KHR_float_controls2"
        let name = b"SPV_KHR_float_controls2";
        let mut lit: Vec<u8> = name.to_vec();
        lit.push(0);
        while lit.len() % 4 != 0 { lit.push(0); }
        let mut ext = vec![(((1 + lit.len() / 4) as u32) << 16) | 10];
        ext.extend(lit.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        cap_ins.extend(ext);
    }
    ins.push((last_cap, cap_ins));
    // the zero flags constant
    let zero = bound; bound += 1;
    match uint32 {
        Some((uid, end)) => ins.push((end, vec![(4 << 16) | 43, uid, zero, 0])),
        None => {
            let uid = bound; bound += 1;
            ins.push((first_type.expect("no types"), vec![(4 << 16) | 21, uid, 32, 0, (4 << 16) | 43, uid, zero, 0]));
        }
    }
    let mut mode_ins = Vec::new();
    for &(fid, w) in &floats {
        let modes: &[u32] = if flavor == 0 { &[4459, 4462] } else { &[4462] };
        for &m in modes { mode_ins.extend([(4 << 16) | 16, entry, m, w]); }
        if flavor < 2 { mode_ins.extend([(5 << 16) | 331, entry, 6028, fid, zero]); } // OpExecutionModeId
    }
    ins.push((last_mode, mode_ins));
    ins.sort_by_key(|x| x.0);
    let mut out = Vec::with_capacity(spv.len() + 64);
    let mut pos = 0;
    for (at, words) in ins { out.extend_from_slice(&spv[pos..at]); out.extend(words); pos = at; }
    out.extend_from_slice(&spv[pos..]);
    out[3] = bound;
    out
}

struct SpecField { id: u32, ty: String, name: String, default: String, axis: u8 }

fn parse(src: &str) -> (Vec<SpecField>, u32, Vec<(String, String)>) {
    let mut spec = Vec::new();
    let mut bindings = 0u32;
    for line in src.lines() {
        let l = line.split("//").next().unwrap().trim();
        let axis = if line.contains("//@order") { 1 } else if line.contains("//@tile") { 2 } else if line.contains("//@device") { 3 } else { 0 };
        if let Some(p) = l.find("local_size_x_id") {
            let rest = &l[p..];
            let id: u32 = rest.split('=').nth(1).unwrap().trim().trim_end_matches(|c: char| !c.is_ascii_digit()).split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
            spec.push(SpecField { id, ty: "uint".into(), name: "WG_X".into(), default: "64".into(), axis });
        }
        if l.starts_with("layout(constant_id") {
            let id: u32 = l.split('=').nth(1).unwrap().trim().split(')').next().unwrap().trim().parse().unwrap();
            let after = l.split("const ").nth(1).unwrap();
            let mut it = after.split_whitespace();
            let ty = it.next().unwrap().to_string();
            let name = it.next().unwrap().to_string();
            let default = after.split('=').nth(1).unwrap().split(';').next().unwrap().trim().to_string();
            spec.push(SpecField { id, ty, name, default, axis });
        }
        if let Some(p) = l.find("binding = ") {
            let n: u32 = l[p + 10..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
            bindings = bindings.max(n + 1);
        }
    }
    let mut push = Vec::new();
    if let Some(p) = src.find("layout(push_constant)") {
        let body = &src[p..];
        let open = body.find('{').unwrap();
        let close = body.find('}').unwrap();
        for decl in body[open + 1..close].split(';') {
            let d = decl.trim();
            if d.is_empty() { continue; }
            let mut it = d.split_whitespace();
            let ty = it.next().unwrap().to_string();
            let name = it.next().unwrap().to_string();
            push.push((ty, name));
        }
    }
    (spec, bindings, push)
}

fn rust_ty(t: &str) -> &'static str { match t { "uint" => "u32", "int" => "i32", "float" => "f32", "bool" => "bool", _ => panic!("type {t}") } }

fn main() {
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kdir = dir.join("kernels");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
    let mut names: Vec<String> = fs::read_dir(&kdir).unwrap().filter_map(|e| {
        let p = e.unwrap().path();
        (p.extension().map(|x| x == "comp").unwrap_or(false)).then(|| p.file_stem().unwrap().to_string_lossy().to_string())
    }).collect();
    names.sort();

    let glslang = env::var("GLSLANG").unwrap_or_else(|_| "glslangValidator".into());
    let mut code = String::from("// generated by build.rs\n");
    let mut variants = String::new();
    let mut arms_name = String::new();
    let mut arms_spv = String::new();
    let mut arms_hash = String::new();
    let mut arms_bind = String::new();
    let mut arms_push = String::new();
    let mut arms_axes = String::new();
    let mut arms_spv_na = String::new();
    let mut arms_hash_na = String::new();
    let mut arms_act = String::new();
    let mut structs = String::new();
    for n in &names {
        let src_path = kdir.join(format!("{n}.comp"));
        // two modules per kernel: the full one (variant ""), and one built with SPIRIVIA_NOACT (".na"), whose
        // act_apply is the identity; a pipeline with ACT 0 runs the second (see common.glsl)
        let mut hashes_by: Vec<Vec<[u8; 32]>> = Vec::new();
        for (var, defs) in [("", vec![]), (".na", vec!["-DSPIRIVIA_NOACT"])] {
        let spv_path = out.join(format!("{n}{var}.raw.spv"));
        let st = Command::new(&glslang).args(["-V", "--target-env", "vulkan1.3"]).args(&defs).arg(format!("-I{}", kdir.display())).arg(&src_path).arg("-o").arg(&spv_path).output().expect("glslangValidator not found (use the repo gpu dev shell)");
        if !st.status.success() { panic!("glslang failed for {n}:\n{}{}", String::from_utf8_lossy(&st.stdout), String::from_utf8_lossy(&st.stderr)); }
        let raw = words(&fs::read(&spv_path).unwrap());
        let mut hashes = Vec::new();
        for fl in 0..3u32 {
            let patched = patch_float_controls(&raw, fl);
            let bytes: Vec<u8> = patched.iter().flat_map(|w| w.to_le_bytes()).collect();
            let fin = out.join(format!("{n}{var}.f{fl}.spv"));
            fs::write(&fin, &bytes).unwrap();
            let v = Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&fin).output().expect("spirv-val not found");
            if !v.status.success() { panic!("spirv-val failed for {n}{var} flavor {fl}: {}{}", String::from_utf8_lossy(&v.stdout), String::from_utf8_lossy(&v.stderr)); }
            hashes.push(*blake3::hash(&bytes).as_bytes());
        }
        hashes_by.push(hashes);
        }
        let hashes = hashes_by[0].clone();
        let c = camel(n);
        let (spec, bindings, push) = parse(&fs::read_to_string(&src_path).unwrap());
        variants += &format!("    {c},\n");
        arms_name += &format!("            Kernel::{c} => \"{n}\",\n");
        arms_spv += &format!("            Kernel::{c} => [&include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.f0.spv\"))[..], &include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.f1.spv\"))[..], &include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.f2.spv\"))[..]],\n");
        arms_hash += &format!("            Kernel::{c} => [{:?}, {:?}, {:?}],\n", hashes[0], hashes[1], hashes[2]);
        let hn = &hashes_by[1];
        arms_spv_na += &format!("            Kernel::{c} => [&include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.na.f0.spv\"))[..], &include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.na.f1.spv\"))[..], &include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.na.f2.spv\"))[..]],\n");
        arms_hash_na += &format!("            Kernel::{c} => [{:?}, {:?}, {:?}],\n", hn[0], hn[1], hn[2]);
        let act = spec.iter().find(|f| f.name == "ACT" && f.default.trim_end_matches('u') == "0").map(|f| format!("Some({})", f.id)).unwrap_or_else(|| "None".into());
        arms_act += &format!("            Kernel::{c} => {act},\n");
        let axes: Vec<String> = spec.iter().filter(|f| f.axis == 1 || f.axis == 2).map(|f| format!("({}, {})", f.id, if f.axis == 1 { "Axis::Order" } else { "Axis::Tile" })).collect();
        arms_axes += &format!("            Kernel::{c} => &[{}],\n", axes.join(", "));
        arms_bind += &format!("            Kernel::{c} => {bindings},\n");
        arms_push += &format!("            Kernel::{c} => {},\n", push.len() * 4);
        // Spec struct
        structs += &format!("#[allow(non_snake_case)]\n#[derive(Clone, Copy, Debug, PartialEq)]\npub struct {c}Spec {{\n");
        for f in &spec { structs += &format!("    pub {}: {},\n", f.name, rust_ty(&f.ty)); }
        structs += "}\n";
        structs += &format!("impl Default for {c}Spec {{ fn default() -> Self {{ Self {{\n");
        for f in &spec {
            let d = match f.ty.as_str() { "float" => format!("{}f32", f.default.trim_end_matches('f')), "uint" => format!("{}u32", f.default.trim_end_matches('u')), "int" => format!("{}i32", f.default), _ => f.default.clone() };
            structs += &format!("        {}: {},\n", f.name, d);
        }
        structs += "    } } }\n";
        structs += &format!("impl SpecT for {c}Spec {{\n    const KERNEL: Kernel = Kernel::{c};\n    fn entries(&self) -> Vec<(u32, u32)> {{ vec![\n");
        for f in &spec {
            let v = match f.ty.as_str() { "bool" => format!("self.{} as u32", f.name), "float" => format!("self.{}.to_bits()", f.name), "int" => format!("self.{} as u32", f.name), _ => format!("self.{}", f.name) };
            structs += &format!("        ({}, {v}),\n", f.id);
        }
        let sg = if spec.iter().any(|f| f.name == "HW") { "if self.HW == 0 { None } else { Some(self.HW) }" } else if spec.iter().any(|f| f.name == "SG") { "Some(self.SG)" } else { "None" };
        let wg = if spec.iter().any(|f| f.name == "WG_X") { "Some(self.WG_X)" } else { "None" };
        structs += &format!("    ] }}\n    fn subgroup(&self) -> Option<u32> {{ {sg} }}\n    fn wg_x(&self) -> Option<u32> {{ {wg} }}\n}}\n");
        structs += &format!("impl {c}Spec {{\n    /// The spec from (constant id, value) entries; ids not given keep their default.\n    pub fn from_entries(e: &[(u32, u32)]) -> Self {{ let mut s = Self::default(); for &(id, v) in e {{ match id {{\n");
        for f in &spec {
            let conv = match f.ty.as_str() { "bool" => "v != 0", "float" => "f32::from_bits(v)", "int" => "v as i32", _ => "v" };
            structs += &format!("            {} => s.{} = {conv},\n", f.id, f.name);
        }
        structs += "            _ => {}\n        } } s }\n";
        structs += &format!("    /// The semantic part (no //@order or //@tile constant): what a model states.\n    pub fn contract(&self) -> {c}Contract {{ {c}Contract {{ {} }} }}\n}}\n", spec.iter().filter(|f| f.axis == 0).map(|f| format!("{}: self.{}", f.name, f.name)).collect::<Vec<_>>().join(", "));
        structs += &format!("/// The math of one {n} op: its spec constants that are neither //@order nor //@tile.\n#[allow(non_snake_case)]\n#[derive(Clone, Copy, Debug, PartialEq)]\npub struct {c}Contract {{\n");
        for f in spec.iter().filter(|f| f.axis == 0) { structs += &format!("    pub {}: {},\n", f.name, rust_ty(&f.ty)); }
        structs += "}\n";
        structs += &format!("impl Default for {c}Contract {{ fn default() -> Self {{ {c}Spec::default().contract() }} }}\n");
        structs += &format!("impl ContractT for {c}Contract {{\n    const KERNEL: Kernel = Kernel::{c};\n    fn entries(&self) -> Vec<(u32, u32)> {{ vec![");
        for f in spec.iter().filter(|f| f.axis == 0) {
            let v = match f.ty.as_str() { "bool" => format!("self.{} as u32", f.name), "float" => format!("self.{}.to_bits()", f.name), "int" => format!("self.{} as u32", f.name), _ => format!("self.{}", f.name) };
            structs += &format!("({}, {v}), ", f.id);
        }
        structs += "] }\n}\n";
        structs += &format!("#[allow(non_snake_case)]\n#[repr(C)]\n#[derive(Clone, Copy, Debug, Default, PartialEq)]\npub struct {c}Push {{\n");
        for (t, nm) in &push { structs += &format!("    pub {nm}: {},\n", rust_ty(t)); }
        structs += "}\n";
        structs += &format!("impl PushT for {c}Push {{\n    const KERNEL: Kernel = Kernel::{c};\n    fn bytes(&self) -> Vec<u8> {{ let mut v = Vec::new();\n");
        for (_, nm) in &push { structs += &format!("        v.extend_from_slice(&self.{nm}.to_le_bytes());\n"); }
        structs += "        v }\n}\n";
    }
    code += &format!("#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]\npub enum Kernel {{\n{variants}}}\n");
    code += &format!("impl Kernel {{\n    pub const ALL: &'static [Kernel] = &[{}];\n", names.iter().map(|n| format!("Kernel::{}", camel(n))).collect::<Vec<_>>().join(", "));
    code += &format!("    pub fn name(self) -> &'static str {{ match self {{\n{arms_name}        }} }}\n");
    code += &format!("    /// SPIR-V of one flavor (0 Strict, 1 NoDenorm, 2 Portable).\n    pub fn spirv_of(self, flavor: usize) -> &'static [u8] {{ (match self {{\n{arms_spv}        }})[flavor] }}\n");
    code += &format!("    pub fn spirv_hash_of(self, flavor: usize) -> [u8; 32] {{ (match self {{\n{arms_hash}        }})[flavor] }}\n");
    code += &format!("    /// SPIR-V built with SPIRIVIA_NOACT (act_apply is the identity): the module of a pipeline whose ACT is 0.\n    pub fn spirv_noact_of(self, flavor: usize) -> &'static [u8] {{ (match self {{\n{arms_spv_na}        }})[flavor] }}\n");
    code += &format!("    pub fn spirv_hash_noact_of(self, flavor: usize) -> [u8; 32] {{ (match self {{\n{arms_hash_na}        }})[flavor] }}\n");
    code += &format!("    /// The ACT spec constant id (default 0), if the kernel has one.\n    pub fn act_id(self) -> Option<u32> {{ match self {{\n{arms_act}        }} }}\n");
    code += &format!("    /// Whether a pipeline with these entries runs the SPIRIVIA_NOACT module (its ACT is 0).\n    pub fn noact(self, entries: &[(u32, u32)]) -> bool {{ self.act_id().is_some_and(|id| entries.iter().rev().find(|e| e.0 == id).map_or(0, |e| e.1) == 0) }}\n");
    code += "    /// The Strict flavor (today's SPIR-V).\n    pub fn spirv(self) -> &'static [u8] { self.spirv_of(0) }\n    pub fn spirv_hash(self) -> [u8; 32] { self.spirv_hash_of(0) }\n";
    code += &format!("    /// Device-choice constants by id: //@order (moves bits, chosen without rows) or //@tile (does not).\n    pub fn axes(self) -> &'static [(u32, Axis)] {{ match self {{\n{arms_axes}        }} }}\n");
    code += &format!("    pub fn bindings(self) -> u32 {{ match self {{\n{arms_bind}        }} }}\n");
    code += &format!("    pub fn push_size(self) -> u32 {{ match self {{\n{arms_push}        }} }}\n}}\n");
    code += "/// Typed specialization constants of one kernel.\npub trait SpecT { const KERNEL: Kernel; fn entries(&self) -> Vec<(u32, u32)>; fn subgroup(&self) -> Option<u32>; fn wg_x(&self) -> Option<u32>; }\n";
    code += "/// Whether a device-choice constant decides bits (Order) or only speed (Tile).\n#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]\npub enum Axis { Order, Tile }\n";
    code += "/// The semantic constants of one kernel (generated from the GLSL annotations).\npub trait ContractT { const KERNEL: Kernel; fn entries(&self) -> Vec<(u32, u32)>; }\n";
    code += "/// Typed push constants of one kernel.\npub trait PushT { const KERNEL: Kernel; fn bytes(&self) -> Vec<u8>; }\n";
    code += &structs;
    fs::write(out.join("kernels.rs"), code).unwrap();

    // crate rev: blake3 over the crate's sources, plus the git rev for humans.
    let mut h = blake3::Hasher::new();
    let mut files = Vec::new();
    collect(&dir.join("src"), &mut files);
    collect(&kdir, &mut files);
    files.push(dir.join("build.rs"));
    files.push(dir.join("Cargo.toml"));
    files.sort();
    for f in &files { h.update(f.strip_prefix(&dir).unwrap().to_string_lossy().as_bytes()); h.update(&fs::read(f).unwrap()); }
    let git = Command::new("git").args(["rev-parse", "--short=12", "HEAD"]).current_dir(&dir).output().ok()
        .filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_else(|| "nogit".into());
    println!("cargo:rustc-env=SPIRIVIA_INFER_SRC_HASH={}", h.finalize().to_hex());
    println!("cargo:rustc-env=SPIRIVIA_INFER_GIT_REV={git}");
}

fn collect(d: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(d).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() { collect(&p, out) } else { out.push(p) }
    }
}
