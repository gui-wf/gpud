//! The texts the "by meaning" tier embeds on the committed fixture library: every passage chunk
//! (`spirivia_library::meaning::chunks`, the indexer's input) and every query of
//! crates/spirivia-embed/eval/committed.toml. Writes {"passages": [...], "queries": [...]} as JSON.
//!
//!   cargo run --example granite_texts -- <repo root> <out.json>
use spirivia_library::{fixture, meaning, scan};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let root = Path::new(&a[1]);
    let lib = root.join("tests/fixtures/library");
    let state = match fixture::verify(&lib) { Ok(v) => scan::scan_verified(&v, &|_, _| {}).expect("scan"), Err(_) => scan::scan(&lib).expect("scan") };
    let passages: Vec<String> = meaning::chunks(&state).into_iter().map(|c| c.text).collect();
    let q: toml::Value = toml::from_str(&std::fs::read_to_string(root.join("crates/spirivia-embed/eval/committed.toml")).unwrap()).unwrap();
    let queries: Vec<String> = q["query"].as_array().unwrap().iter().map(|x| x["q"].as_str().unwrap().to_string()).collect();
    std::fs::write(&a[2], serde_json::to_vec(&serde_json::json!({ "passages": passages, "queries": queries })).unwrap()).unwrap();
    eprintln!("{} passages, {} queries", passages.len(), queries.len());
}
