//! spirivia-gpud [--config FILE.json]: the device owner (see spirivia_infer::serve).
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match args.iter().position(|a| a == "--config").and_then(|i| args.get(i + 1)) {
        Some(p) => {
            let v: serde_json::Value = match std::fs::read(p).map_err(|e| e.to_string()).and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string())) {
                Ok(v) => v,
                Err(e) => { eprintln!("spirivia-gpud: {p}: {e}"); std::process::exit(2) }
            };
            spirivia_infer::serve::ServeConfig::from_json(&v).unwrap_or_else(|e| { eprintln!("spirivia-gpud: {e}"); std::process::exit(2) })
        }
        None => spirivia_infer::serve::ServeConfig::default(),
    };
    match spirivia_infer::serve::serve(cfg) {
        Ok(code) => std::process::exit(code),
        Err(e) => { eprintln!("spirivia-gpud: {e}"); std::process::exit(1) }
    }
}
