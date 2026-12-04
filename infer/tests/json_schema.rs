//! JSON-schema constrained decoding (json_schema.rs) on granite-4.2-3b's own vocabulary. Every output
//! is checked by an independent validator (the `jsonschema` crate), never by the matcher itself.
//!
//! `--ignored`, needs GRANITE_LM_DIR (tokenizer.json; host only, no GPU):
//! - `random_walks_are_valid`: logits from a keyed hash drive the real sampler under the mask, over
//!   clfl's discovered tool schemas (tests/schemas/clfl.json) and the synthetic set; every run that
//!   ends is a valid value, the text the tokenizer decodes is exactly the matcher's bytes, and the
//!   host time of one mask stays under HARD_SLICE_MS.
//!
//! `--ignored`, also needs GRANITE_LM_BLOB (the device):
//! - `granite_fills_tool_arguments`: real generation of tool arguments from clfl-style requests,
//!   greedy and sampled; each ends with a valid value; no submission and no mask over HARD_SLICE_MS;
//!   and a run without a schema is the same as `generate` (the unconstrained path is untouched).
mod common;
use serde_json::Value;
use spirivia_infer::json_schema::{Grammar, Matcher, Vocab};
use spirivia_infer::models::granite_lm::{self, GraniteLm, Sampling, STOP};
use spirivia_infer::plan::HARD_SLICE_MS;
use std::path::Path;
use std::sync::Arc;

fn schemas() -> Vec<(String, String, Value)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/schemas");
    let mut out = Vec::new();
    for f in ["clfl.json", "synthetic.json"] {
        let j: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(f)).unwrap()).unwrap();
        for s in j["schemas"].as_array().unwrap() {
            out.push((s["id"].as_str().unwrap().to_string(), s["summary"].as_str().unwrap_or_default().to_string(), s["schema"].clone()));
        }
    }
    out
}

fn valid(schema: &Value, text: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}: {text:?}"))?;
    let val = jsonschema::validator_for(schema).map_err(|e| e.to_string())?;
    let errs: Vec<String> = val.iter_errors(&v).map(|e| format!("{} at {}", e, e.instance_path)).collect();
    if errs.is_empty() { Ok(v) } else { Err(format!("{text}: {}", errs.join("; "))) }
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
#[ignore]
fn random_walks_are_valid() {
    let dir = std::env::var("GRANITE_LM_DIR").expect("GRANITE_LM_DIR");
    let tok = granite_lm::tokenizer(Path::new(&dir)).unwrap();
    let t0 = std::time::Instant::now();
    let vocab = Vocab::from_tokenizer(&tok, &STOP).unwrap();
    eprintln!("vocab trie: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let n = vocab.len();
    // every byte is a token of its own, so a byte the matcher allows is always reachable
    for b in 0..=255u8 { assert!((0..n as u32).any(|i| vocab.bytes(i) == [b]), "no token for byte {b}"); }
    let (mut runs, mut ended, mut steps, mut max_ms, mut walks, mut hits) = (0, 0, 0usize, 0f64, 0, 0);
    let mut times: Vec<f64> = Vec::new();
    let mut miss: Vec<f64> = Vec::new();
    // closing bytes favoured too, as a model closes what it opened
    let close: Vec<f32> = (0..n as u32).map(|i| if vocab.bytes(i).iter().any(|b| b"\"}]".contains(b)) { 1.5 } else { 0.0 }).collect();
    let base: Vec<f32> = (0..n as u64).map(|i| (splitmix(i) >> 40) as f32 / (1u64 << 24) as f32 * 4.0).collect();
    for (id, _, schema) in schemas() {
        let g = Arc::new(Grammar::compile(&schema).unwrap_or_else(|e| panic!("{id}: {e}")));
        let ts = std::time::Instant::now();
        let ended0 = ended;
        for seed in 0..4u64 {
            let mut m = Matcher::new(g.clone());
            let s = Sampling::default();
            // keyed noise once per run, shifted every step: greedy over it is a random walk
            let mut ids: Vec<u32> = Vec::new();
            let mut done = false;
            for step in 0..300u64 {
                let t = std::time::Instant::now();
                let w0 = m.walks;
                let mask = m.mask(&vocab).unwrap_or_else(|e| panic!("{id} seed {seed} step {step}: {e}; text {:?}", String::from_utf8_lossy(&ids.iter().flat_map(|&i| vocab.bytes(i).to_vec()).collect::<Vec<u8>>())));
                let ms = t.elapsed().as_secs_f64() * 1e3;
                times.push(ms);
                if m.walks > w0 { miss.push(ms); }
                max_ms = max_ms.max(ms);
                // shorter tokens favoured so strings end now and then
                let shift = splitmix(seed << 32 ^ step) as usize;
                let lg: Vec<f32> = (0..n).map(|i| base[(i + shift) % n] - vocab.bytes(i as u32).len() as f32 + close[i]).collect();
                let t = granite_lm::sample_in(&lg, &s, step, Some(&mask));
                assert!(mask.allows(t), "{id}: the sampler left the mask");
                steps += 1;
                if STOP.contains(&t) { done = true; break; }
                assert!(m.advance(&vocab, t), "{id}: a masked token does not advance");
                ids.push(t);
                if m.closed() { done = true; break; }
            }
            runs += 1;
            let bytes: Vec<u8> = ids.iter().flat_map(|&i| vocab.bytes(i).to_vec()).collect();
            if done {
                let text = String::from_utf8(bytes).unwrap_or_else(|e| panic!("{id}: a finished value is not UTF-8: {e}"));
                ended += 1;
                assert_eq!(tok.decode(&ids, true).unwrap(), text, "{id}: the tokenizer decodes other text than the matcher saw");
                valid(&schema, &text).unwrap_or_else(|e| panic!("{id} seed {seed}: {e}"));
            }
            walks += m.walks;
            hits += m.hits;
        }
        eprintln!("{id}: {} of 4 ended, {:.1} s", ended - ended0, ts.elapsed().as_secs_f64());
    }
    times.sort_by(f64::total_cmp);
    let p50 = times[times.len() / 2];
    miss.sort_by(f64::total_cmp);
    eprintln!("cache misses: {} masks, p50 {:.2} ms, p99 {:.2} ms", miss.len(), miss[miss.len() / 2], miss[miss.len() * 99 / 100]);
    eprintln!("{runs} runs, {ended} ended with a value, {steps} steps; masks walked {walks}, cached {hits}; mask ms p50 {p50:.2} max {max_ms:.2}");
    assert!(ended > 0);
    assert!(max_ms <= HARD_SLICE_MS, "a mask took {max_ms:.1} ms of host time");
}

/// The prompt clfl sends (src/engine.rs): the schema in the system turn, the request as the user's.
fn clfl_prompt(schema: &Value, said: &str) -> Vec<(String, String)> {
    vec![("system".into(), format!("Fill the arguments of one API operation from the user's request. Reply with one JSON object only, matching this JSON Schema, using only values the request states. Omit what it does not state.\nSchema: {schema}")),
        ("user".into(), said.into())]
}

#[test]
#[ignore]
fn granite_fills_tool_arguments() {
    let blob = std::env::var("GRANITE_LM_BLOB").expect("GRANITE_LM_BLOB");
    let dir = std::env::var("GRANITE_LM_DIR").expect("GRANITE_LM_DIR");
    let mut dev = common::open();
    let mut g = GraniteLm::load(&mut dev, Path::new(&dir), Path::new(&blob), granite_lm::DEFAULT_DEC, granite_lm::SLICE_MS).unwrap();
    let all = schemas();
    let pick = |id: &str| all.iter().find(|s| s.0 == id).unwrap().2.clone();
    let cases = [
        ("tool:docs", "how do I purge the cache by tag?"),
        ("tool:submit_feedback", "send feedback: listing DNS records times out and I could not work around it"),
        ("tool:whoami", "who am I logged in as"),
        ("cloudflare:GET /accounts/{account_id}", "show me account 023e105f4ecef8ad9ca31a8372d0c353"),
        ("tool:execute", "list the zones of my account"),
        ("dns-record", "add an A record for www pointing nowhere yet, ttl 300, proxied"),
        ("purge", "purge the tags blog and shop-2 on zone 023e105f4ecef8ad9ca31a8372d0c353"),
    ];
    for (id, said) in cases {
        let schema = pick(id);
        let grammar = Arc::new(Grammar::compile(&schema).unwrap());
        let prompt = g.encode(&granite_lm::render(&clfl_prompt(&schema, said)).unwrap()).unwrap();
        for s in [Sampling::default(), Sampling { temperature: 0.8, top_p: 0.95, seed: 7, ..Sampling::default() }] {
            let t = std::time::Instant::now();
            let run = g.generate_with(&mut dev, prompt.clone(), 300, None, false, Sampling { schema: Some(grammar.clone()), ..s.clone() }).unwrap();
            let text = g.text(&run);
            eprintln!("{id} (t={}): {} tokens, {:.2} s wall, {:.2} gpu-s, {:.3} cpu-s, finish {}: {text:?}", s.temperature, run.tokens.len(), t.elapsed().as_secs_f64(), run.cost.gpu_s, run.cost.cpu_s, run.finish.name());
            // greedy must finish; a sampled run may ramble past the budget (a long code string)
            if s.temperature == 0.0 { assert_eq!(run.finish, granite_lm::Finish::Stop, "{id}: no complete value in 300 tokens"); }
            if run.finish == granite_lm::Finish::Stop { valid(&schema, &text).unwrap_or_else(|e| panic!("{id}: {e}")); }
        }
    }
    // the unconstrained path: a default Sampling through generate_with is generate, bit for bit
    let p = g.encode(&granite_lm::render(&clfl_prompt(&pick("tool:docs"), "how do I purge the cache by tag?")).unwrap()).unwrap();
    let a = g.generate(&mut dev, p.clone(), 64, None, true).unwrap();
    let b = g.generate_with(&mut dev, p, 64, None, true, Sampling::default()).unwrap();
    assert_eq!(a.tokens, b.tokens);
    eprintln!("max slice {:.2} ms, max mask {:.2} ms, mask total {:.3} s", g.max_slice_ms, g.max_mask_ms, g.mask_s);
    assert!(g.max_slice_ms <= HARD_SLICE_MS, "a submission took {:.2} ms", g.max_slice_ms);
    assert!(g.max_mask_ms <= HARD_SLICE_MS, "a mask took {:.2} ms of host time", g.max_mask_ms);
    common::assert_no_validation_messages(&dev);
    g.free(&mut dev);
}
