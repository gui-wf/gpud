//! JSON-schema constrained decoding: the set of tokens a generation may choose next.
//!
//! A generation is a sequence of choices among the vocabulary. Without a schema every token may be
//! chosen and the sampler runs exactly as it always did (no mask is built, so no bit moves). With a
//! schema, each decode step first asks the `Matcher` which tokens keep the text a prefix of some
//! value the schema accepts, and the sampler picks among those only (logit masking: the others are
//! never candidates). The schema therefore decides the end too: once the value is complete and
//! nothing can extend it, the run stops without spending a step on the end token.
//!
//! Pieces:
//! - `Grammar`: a schema compiled once, on the connection thread, before the request is queued. An
//!   assertion keyword the matcher cannot enforce is refused (`input` error naming it), never
//!   silently dropped, so a constrained output is valid by construction. Annotations (`description`,
//!   `title`, `$schema`, `default`, `examples`, `format`, ...) are ignored, as JSON Schema says.
//! - `Matcher`: a pushdown automaton over output bytes (a stack of frames: object, array, string,
//!   number, literal), advanced by the bytes of each chosen token.
//! - `Vocab`: every non-special token's bytes (byte-level BPE decoded once) in a trie. A mask walks
//!   the trie with the matcher, so a prefix the matcher refuses prunes every token under it. Masks
//!   are cached per matcher state: inside a free string the state repeats and the walk is skipped.
//!
//! Supported: `type` (one or a list), `properties`, `required`, `additionalProperties` (bool or
//! schema), `items`, `minItems`, `maxItems`, `enum`, `const`, `minLength`, `maxLength`, `pattern`
//! (ECMA-262 semantics: unanchored search; `\d`, `\w`, `\b`, `\s` and `.` as ECMA defines them), and
//! `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` on integers (read exactly). A pattern
//! string tracks the fewest characters the pattern still needs, so `maxLength` never strands it.
//! Refused: references and combinators (`$ref`, `allOf`, `anyOf`, `oneOf`, `not`, `if`), bounds on
//! non-integer numbers or as fractions past 2^53, `minLength` beside `pattern`, `multipleOf`,
//! `uniqueItems`, `patternProperties`, `propertyNames`, `min/maxProperties`, `prefixItems`,
//! `contains`, `unevaluated*`, `dependent*`.
//!
//! Output shape: whitespace between tokens is free but at most `WS_MAX` bytes per gap (so a model
//! cannot spin in whitespace); `enum`/`const` values are emitted in serde_json's compact form; an
//! object key is never repeated; numbers have at most 20 integer and 2 exponent digits (they stay
//! finite as f64, which serde_json requires); `\u` escapes of surrogates are refused (a non-BMP
//! character is written as raw UTF-8), and in a pattern string `\u` writes only control characters.
//! Every one of these narrows the encoding, never the set of values, except the number digits.

use regex_automata::dfa::{dense, Automaton, StartKind};
use regex_automata::util::primitives::StateID;
use regex_automata::util::start;
use regex_automata::{Anchored, MatchKind};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Whitespace bytes allowed in one gap between tokens of the JSON text.
pub const WS_MAX: u8 = 2;
/// Digits of a number's integer part and of its exponent: every number stays finite as an f64.
const INT_DIGITS: u8 = 20;
const EXP_DIGITS: u8 = 2;
/// Masks kept per matcher (distinct states); a free string repeats one state, so this is plenty.
const MASK_CACHE: usize = 4096;

const T_NULL: u8 = 1;
const T_BOOL: u8 = 2;
const T_OBJ: u8 = 4;
const T_ARR: u8 = 8;
const T_STR: u8 = 16;
const T_NUM: u8 = 32;
const T_INT: u8 = 64;
const T_ALL: u8 = 127;
/// The schema `true` (any value): node 0.
const ANY: u32 = 0;

const REFUSED: [&str; 24] = [
    "$ref", "$dynamicRef", "$recursiveRef", "allOf", "anyOf", "oneOf", "not", "if", "then", "else", "dependentRequired", "dependentSchemas",
    "dependencies", "patternProperties", "propertyNames", "minProperties", "maxProperties", "prefixItems", "contains", "minContains",
    "maxContains", "unevaluatedProperties", "unevaluatedItems", "multipleOf",
];
const STRING_KEYS: [&str; 3] = ["minLength", "maxLength", "pattern"];
const BOUND_KEYS: [&str; 4] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

#[derive(Clone, Debug, Default)]
struct Prop { raw: Vec<u8>, name: String, hash: u64, node: Option<u32>, required: bool }

#[derive(Clone, Debug, Default)]
struct Node {
    /// `enum`/`const`: the accepted values, compact JSON bytes. A literal node is nothing else.
    lit: Option<Vec<Vec<u8>>>,
    types: u8,
    min_len: u32,
    max_len: Option<u32>,
    pattern: Option<usize>,
    lo: Option<i128>,
    hi: Option<i128>,
    props: Vec<Prop>,
    /// Schema of keys `properties` does not name; None: no other key.
    extra: Option<u32>,
    items: u32,
    min_items: u32,
    max_items: Option<u32>,
}

impl Node {
    fn any() -> Node { Node { types: T_ALL, extra: Some(ANY), items: ANY, ..Node::default() } }
    fn tracks_str(&self) -> bool { self.min_len > 0 || self.max_len.is_some() || self.pattern.is_some() }
    fn bounded(&self) -> bool { self.lo.is_some() || self.hi.is_some() }
}

/// A compiled `pattern`: its DFA over UTF-8 bytes, and for every live state the fewest characters
/// still needed to match (so `maxLength` is checked against what the pattern still requires).
struct Pattern { dfa: dense::DFA<Vec<u32>>, start: StateID, dist: HashMap<StateID, u32> }

/// Fewest characters from each state to a match: a 0-1 BFS backwards over the byte edges, where a
/// UTF-8 continuation byte costs nothing (it ends a character the lead byte already counted).
fn char_dist(d: &dense::DFA<Vec<u32>>, start: StateID) -> Result<HashMap<StateID, u32>, String> {
    let mut ids = vec![start];
    let mut idx: HashMap<StateID, usize> = HashMap::from([(start, 0)]);
    let mut rev: Vec<Vec<(usize, u8)>> = vec![Vec::new()];
    let mut i = 0;
    while i < ids.len() {
        let s = ids[i];
        for b in 0..=255u8 {
            let t = d.next_state(s, b);
            if d.is_dead_state(t) { continue; }
            let j = *idx.entry(t).or_insert_with(|| { ids.push(t); rev.push(Vec::new()); ids.len() - 1 });
            rev[j].push((i, b));
        }
        if ids.len() > 100_000 { return Err("more than 100000 states".into()); }
        i += 1;
    }
    let mut dist = vec![u32::MAX; ids.len()];
    let mut q = std::collections::VecDeque::new();
    for (k, &s) in ids.iter().enumerate() { if d.is_match_state(d.next_eoi_state(s)) { dist[k] = 0; q.push_back(k); } }
    while let Some(u) = q.pop_front() {
        for &(p, b) in &rev[u] {
            let w = if (0x80..=0xBF).contains(&b) { 0 } else { 1 };
            if dist[u] + w < dist[p] { dist[p] = dist[u] + w; if w == 0 { q.push_front(p) } else { q.push_back(p) } }
        }
    }
    Ok(ids.into_iter().zip(dist).filter(|x| x.1 != u32::MAX).collect())
}

/// A compiled schema. Immutable; shared by every run that uses it.
pub struct Grammar { nodes: Vec<Node>, root: u32, patterns: Vec<Pattern> }

impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "Grammar({} nodes, {} patterns)", self.nodes.len(), self.patterns.len()) }
}

fn type_bit(t: &str) -> Option<u8> {
    Some(match t { "null" => T_NULL, "boolean" => T_BOOL, "object" => T_OBJ, "array" => T_ARR, "string" => T_STR, "number" => T_NUM | T_INT, "integer" => T_INT, _ => return None })
}

fn value_bits(v: &Value) -> u8 {
    match v {
        Value::Null => T_NULL,
        Value::Bool(_) => T_BOOL,
        Value::Object(_) => T_OBJ,
        Value::Array(_) => T_ARR,
        Value::String(_) => T_STR,
        Value::Number(n) => if n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|x| x.fract() == 0.0) { T_NUM | T_INT } else { T_NUM },
    }
}

/// ECMA-262's `\s`: WhiteSpace and LineTerminator.
const ECMA_S: &str = "[\\t\\n\\x0B\\x0C\\r \\xA0\\x{1680}\\x{2000}-\\x{200A}\\x{2028}\\x{2029}\\x{202F}\\x{205F}\\x{3000}\\x{FEFF}]";

/// ECMA-262 classes to their ASCII meaning (Rust's are Unicode). Inside a bracket `\b` is backspace.
fn ecma(p: &str) -> String {
    let mut out = String::new();
    let mut it = p.chars();
    let mut depth = 0usize;
    while let Some(c) = it.next() {
        match c {
            '\\' => match it.next() {
                Some('d') => out += "[0-9]",
                Some('D') => out += "[^0-9]",
                Some('w') => out += "[0-9A-Za-z_]",
                Some('W') => out += "[^0-9A-Za-z_]",
                Some('b') if depth > 0 => out += "\\x08",
                Some('b') => out += "(?-u:\\b)",
                Some('B') => out += "(?-u:\\B)",
                Some('s') => out += ECMA_S,
                Some('S') => { out += "[^"; out += &ECMA_S[1..]; }
                Some(x) => { out.push('\\'); out.push(x); }
                None => out.push('\\'),
            },
            '.' if depth == 0 => out += "[^\\n\\r\\x{2028}\\x{2029}]",
            '[' => { depth += 1; out.push(c); }
            ']' if depth > 0 => { depth -= 1; out.push(c); }
            _ => out.push(c),
        }
    }
    out
}

impl Grammar {
    /// The pattern state `st` can still reach a match within the string's maxLength, `chars` counted.
    fn fits(&self, n: &Node, st: StateID, chars: u32) -> bool {
        match self.patterns[n.pattern.unwrap()].dist.get(&st) { None => false, Some(&d) => n.max_len.is_none_or(|m| chars.saturating_add(d) <= m) }
    }

    /// Compile a JSON Schema (an object or a boolean). Err names the refused or malformed keyword.
    pub fn compile(schema: &Value) -> Result<Grammar, String> {
        let mut g = Grammar { nodes: vec![Node::any()], root: ANY, patterns: Vec::new() };
        g.root = g.node(schema, "#")?;
        Ok(g)
    }

    fn node(&mut self, s: &Value, at: &str) -> Result<u32, String> {
        let o = match s {
            Value::Bool(true) => return Ok(ANY),
            Value::Bool(false) => return Err(format!("{at}: the schema false admits no value")),
            Value::Object(o) => o,
            _ => return Err(format!("{at}: a schema is an object or a boolean")),
        };
        if let Some(k) = o.keys().find(|k| REFUSED.contains(&k.as_str())) { return Err(format!("{at}/{k}: not supported by the constraint")); }
        if o.get("uniqueItems").is_some_and(|v| v != &Value::Bool(false)) { return Err(format!("{at}/uniqueItems: not supported by the constraint")); }
        let mut n = Node::any();
        n.types = match o.get("type") {
            None => T_ALL,
            Some(Value::String(t)) => type_bit(t).ok_or(format!("{at}/type: unknown type {t}"))?,
            Some(Value::Array(a)) => {
                let mut b = 0;
                for t in a { b |= t.as_str().and_then(type_bit).ok_or(format!("{at}/type: {t} is not a type name"))?; }
                b
            }
            Some(t) => return Err(format!("{at}/type: {t} is not a type")),
        };
        if n.types == 0 { return Err(format!("{at}/type: an empty list admits no value")); }
        let mut lits: Option<Vec<Value>> = None;
        if let Some(e) = o.get("enum") { lits = Some(e.as_array().ok_or(format!("{at}/enum: not a list"))?.clone()); }
        if let Some(c) = o.get("const") { lits = Some(match lits { None => vec![c.clone()], Some(l) => l.into_iter().filter(|x| x == c).collect() }); }
        if let Some(l) = lits {
            if let Some(k) = o.keys().find(|k| STRING_KEYS.contains(&k.as_str()) || BOUND_KEYS.contains(&k.as_str())
                || ["properties", "required", "additionalProperties", "items", "minItems", "maxItems"].contains(&k.as_str())) {
                return Err(format!("{at}/{k}: not supported beside enum or const"));
            }
            let mut out: Vec<Vec<u8>> = Vec::new();
            for v in l.iter().filter(|v| value_bits(v) & n.types != 0) {
                let b = serde_json::to_vec(v).map_err(|e| e.to_string())?;
                if !out.contains(&b) { out.push(b); }
            }
            if out.is_empty() { return Err(format!("{at}/enum: no value of an allowed type")); }
            // sorted: the values sharing a prefix are a contiguous range
            out.sort();
            if out.len() > u16::MAX as usize { return Err(format!("{at}/enum: more than {} values", u16::MAX)); }
            n.lit = Some(out);
            self.nodes.push(n);
            return Ok(self.nodes.len() as u32 - 1);
        }
        let uint = |k: &str| -> Result<Option<u32>, String> {
            match o.get(k) { None => Ok(None), Some(v) => v.as_u64().filter(|&x| x <= u32::MAX as u64).map(|x| Some(x as u32)).ok_or(format!("{at}/{k}: a non-negative integer")) }
        };
        // strings
        n.min_len = uint("minLength")?.unwrap_or(0);
        n.max_len = uint("maxLength")?;
        if n.max_len.is_some_and(|m| m < n.min_len) && n.types == T_STR { return Err(format!("{at}: maxLength below minLength")); }
        if let Some(p) = o.get("pattern") {
            let p = p.as_str().ok_or(format!("{at}/pattern: a string"))?;
            let re = format!("(?s:.*)(?:{})(?s:.*)", ecma(p));
            let dfa = dense::Builder::new()
                .configure(dense::Config::new().minimize(true).match_kind(MatchKind::All).start_kind(StartKind::Anchored).dfa_size_limit(Some(64 << 20)))
                .build(&re).map_err(|e| format!("{at}/pattern: {e}"))?;
            let start = dfa.start_state(&start::Config::new().anchored(Anchored::Yes)).map_err(|e| format!("{at}/pattern: {e}"))?;
            let dist = char_dist(&dfa, start).map_err(|e| format!("{at}/pattern: {e}"))?;
            let Some(&d0) = dist.get(&start) else { return Err(format!("{at}/pattern: matches no string")) };
            // a length floor beside a pattern needs the set of lengths the pattern allows, not only its
            // shortest: refused rather than risk a string with no way to end
            if n.min_len > 0 { return Err(format!("{at}: minLength beside pattern is not supported by the constraint")); }
            if n.max_len.is_some_and(|m| d0 > m) { n.max_len = Some(0); n.min_len = 1; }
            self.patterns.push(Pattern { dfa, start, dist });
            n.pattern = Some(self.patterns.len() - 1);
        }
        // numbers
        if BOUND_KEYS.iter().any(|k| o.contains_key(*k)) && n.types & (T_NUM | T_INT) != 0 {
            if n.types & T_NUM != 0 { return Err(format!("{at}: bounds are supported on integers only (type integer)")); }
            // read exactly: integers as written, a fraction only where f64 still holds every integer
            let num = |k: &str, up: bool| -> Result<Option<i128>, String> {
                let Some(v) = o.get(k) else { return Ok(None) };
                if let Some(i) = v.as_i64() { return Ok(Some(i as i128)); }
                if let Some(u) = v.as_u64() { return Ok(Some(u as i128)); }
                let x = v.as_f64().ok_or(format!("{at}/{k}: a number"))?;
                if x.is_nan() || x.abs() > 9_007_199_254_740_992.0 { return Err(format!("{at}/{k}: a non-integer bound beyond 2^53")); }
                Ok(Some(if up { x.ceil() } else { x.floor() } as i128))
            };
            let mut lo = num("minimum", true)?;
            let mut hi = num("maximum", false)?;
            if let Some(x) = num("exclusiveMinimum", false)? { let v = x + 1; lo = Some(lo.map_or(v, |l| l.max(v))); }
            if let Some(x) = num("exclusiveMaximum", true)? { let v = x - 1; hi = Some(hi.map_or(v, |h| h.min(v))); }
            if let (Some(l), Some(h)) = (lo, hi) && l > h && n.types == T_INT { return Err(format!("{at}: no integer between the bounds")); }
            n.lo = lo;
            n.hi = hi;
        }
        // objects
        let req: Vec<String> = match o.get("required") {
            None => Vec::new(),
            Some(r) => r.as_array().ok_or(format!("{at}/required: a list"))?.iter().map(|x| x.as_str().map(str::to_string).ok_or(format!("{at}/required: strings"))).collect::<Result<_, _>>()?,
        };
        n.extra = match o.get("additionalProperties") {
            None | Some(Value::Bool(true)) => Some(ANY),
            Some(Value::Bool(false)) => None,
            Some(s) => Some(self.node(s, &format!("{at}/additionalProperties"))?),
        };
        if let Some(p) = o.get("properties") {
            for (k, s) in p.as_object().ok_or(format!("{at}/properties: an object"))? {
                let node = match s { Value::Bool(false) => None, s => Some(self.node(s, &format!("{at}/properties/{k}"))?) };
                let raw = serde_json::to_vec(&Value::String(k.clone())).map_err(|e| e.to_string())?;
                n.props.push(Prop { raw: raw[1..raw.len() - 1].to_vec(), name: k.clone(), hash: name_hash(k), node, required: false });
            }
        }
        for r in &req {
            match n.props.iter_mut().find(|p| &p.name == r) {
                Some(p) if p.node.is_none() => if n.types == T_OBJ { return Err(format!("{at}/required: {r} is required and forbidden")) },
                Some(p) => p.required = true,
                None => match n.extra {
                    Some(x) => {
                        let raw = serde_json::to_vec(&Value::String(r.clone())).map_err(|e| e.to_string())?;
                        n.props.push(Prop { raw: raw[1..raw.len() - 1].to_vec(), name: r.clone(), hash: name_hash(r), node: Some(x), required: true });
                    }
                    None => if n.types == T_OBJ { return Err(format!("{at}/required: {r} is not a property and no other key is allowed")) },
                },
            }
        }
        // a required forbidden key makes objects impossible: drop the type when others remain
        if n.props.iter().any(|p| p.required && p.node.is_none()) || req.iter().any(|r| !n.props.iter().any(|p| &p.name == r)) { n.types &= !T_OBJ; }
        if n.props.len() > u16::MAX as usize { return Err(format!("{at}/properties: more than {} keys", u16::MAX)); }
        // arrays
        match o.get("items") {
            None | Some(Value::Bool(true)) => n.items = ANY,
            Some(Value::Bool(false)) => { n.items = ANY; n.max_items = Some(0); }
            Some(Value::Array(_)) => return Err(format!("{at}/items: a list of schemas (tuple form) is not supported")),
            Some(s) => n.items = self.node(s, &format!("{at}/items"))?,
        }
        n.min_items = uint("minItems")?.unwrap_or(0);
        let mi = uint("maxItems")?;
        n.max_items = match (n.max_items, mi) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
        if n.max_items.is_some_and(|m| m < n.min_items) { n.types &= !T_ARR; }
        if n.max_len.is_some_and(|m| m < n.min_len) { n.types &= !T_STR; }
        if n.types == 0 { return Err(format!("{at}: no value satisfies the schema")); }
        self.nodes.push(n);
        Ok(self.nodes.len() as u32 - 1)
    }
}

// ------------------------------------------------------------------------------------------ matcher

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Num { Start, Sign, Zero, Int, Dot, Frac, E, ESign, Exp }

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Esc { No, Slash, U(u8, u32) }

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Utf8 { need: u8, cp: u32, lo: u8, hi: u8 }

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Key {
    /// Only declared keys: the candidates still matching (indices into props) and the byte position.
    Closed { alive: Vec<u16>, pos: u32 },
    /// Any key: the FNV-1a hash (64 bits) of the decoded name so far, so a state stays small.
    Open { h: u64 },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Ph { Open, Comma, Key, Colon, Val, After }

/// Which schema the current object value follows: a declared property, or the other-keys schema.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Cur { None, Prop(u16), Extra }

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Frame {
    Root { done: bool },
    Value { node: u32, ws: u8 },
    Kw { word: &'static [u8], pos: u8 },
    Lit { node: u32, pos: u32, lo: u32, hi: u32 },
    Num { node: u32, ph: Num, neg: bool, mag: Option<i128>, digits: u8 },
    Str { node: u32, key: Option<Key>, chars: u32, esc: Esc, utf8: Utf8, dfa: Option<StateID> },
    Obj { node: u32, ph: Ph, used: Vec<bool>, extras: Vec<u64>, cur: Cur, ws: u8 },
    Arr { node: u32, ph: Ph, count: u32, ws: u8 },
}

const NO_UTF8: Utf8 = Utf8 { need: 0, cp: 0, lo: 0x80, hi: 0xBF };

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;
fn fnv(h: u64, c: char) -> u64 { let mut b = [0u8; 4]; c.encode_utf8(&mut b).bytes().fold(h, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3)) }
fn name_hash(s: &str) -> u64 { s.chars().fold(FNV0, fnv) }

fn is_ws(b: u8) -> bool { matches!(b, b' ' | b'\n' | b'\r' | b'\t') }

/// Could an integer whose digits so far are `mag` (None: only the sign) still land in [lo, hi]?
/// `more`: digits may follow. The reachable magnitudes are mag, then [10 mag, 10 mag + 9], ...
fn int_viable(neg: bool, mag: Option<i128>, more: bool, lo: Option<i128>, hi: Option<i128>) -> bool {
    let inr = |x: i128| lo.is_none_or(|l| x >= l) && hi.is_none_or(|h| x <= h);
    let Some(v) = mag else {
        // "-": "-0" is zero, otherwise any negative integer
        return inr(0) || lo.unwrap_or(i128::MIN) <= hi.unwrap_or(i128::MAX).min(-1);
    };
    if !more || v == 0 { return inr(if neg { -v } else { v }); }
    let (mut base, mut width) = (v, 1i128);
    loop {
        let (a, b) = (base, base + width - 1);
        let (x, y) = if neg { (-b, -a) } else { (a, b) };
        if lo.is_none_or(|l| y >= l) && hi.is_none_or(|h| x <= h) { return true; }
        if (!neg && hi.is_some_and(|h| x > h)) || (neg && lo.is_some_and(|l| y < l)) { return false; }
        match (base.checked_mul(10), width.checked_mul(10)) { (Some(b2), Some(w2)) if b2.checked_add(w2).is_some() => { base = b2; width = w2; } _ => return false }
    }
}

/// The automaton's state: a stack of frames, the top one owned and the rest shared (a mask walk
/// clones a state per trie edge, and a byte almost always changes the top frame only). Equal
/// states have equal futures, so masks are cached by state.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct State { top: Frame, below: Option<Arc<Link>> }

#[derive(PartialEq, Eq, Hash, Debug)]
struct Link { f: Frame, next: Option<Arc<Link>> }

impl State {
    fn new(g: &Grammar) -> State { State { top: Frame::Value { node: g.root, ws: 0 }, below: Some(Arc::new(Link { f: Frame::Root { done: false }, next: None })) } }

    fn push(&mut self, f: Frame) {
        let old = std::mem::replace(&mut self.top, f);
        self.below = Some(Arc::new(Link { f: old, next: self.below.take() }));
    }

    /// The top frame off; its parent becomes the top (copied out when shared).
    fn pop_frame(&mut self) -> Option<Frame> {
        let l = self.below.take()?;
        let l = Arc::try_unwrap(l).unwrap_or_else(|a| Link { f: a.f.clone(), next: a.next.clone() });
        self.below = l.next;
        Some(std::mem::replace(&mut self.top, l.f))
    }

    /// The value is complete and nothing can extend it: only the end remains.
    pub fn closed(&self) -> bool { self.below.is_none() && matches!(self.top, Frame::Root { done: true }) }

    /// The value may end here (complete; a top-level number or literal could also go on).
    pub fn can_end(&self, g: &Grammar) -> bool {
        if self.closed() { return true; }
        match &self.below { Some(l) if l.next.is_none() && l.f == (Frame::Root { done: false }) => self.terminal(g, &self.top), _ => false }
    }

    fn terminal(&self, g: &Grammar, f: &Frame) -> bool {
        match f {
            Frame::Num { node, ph, neg, mag, .. } => matches!(ph, Num::Zero | Num::Int | Num::Frac | Num::Exp) && {
                let n = &g.nodes[*node as usize];
                !n.bounded() || int_viable(*neg, *mag, false, n.lo, n.hi)
            },
            Frame::Lit { node, pos, lo, .. } => g.nodes[*node as usize].lit.as_ref().unwrap()[*lo as usize].len() == *pos as usize,
            _ => false,
        }
    }

    /// Pop the finished top frame into its parent. False when the parent refuses it (a repeated key).
    fn pop(&mut self, g: &Grammar) -> bool {
        let Some(f) = self.pop_frame() else { return false };
        match Some(&mut self.top) {
            Some(Frame::Root { done }) => { *done = true; true }
            Some(Frame::Obj { node, ph, used, extras, cur, ws }) => {
                let n = &g.nodes[*node as usize];
                *ws = 0;
                match *ph {
                    Ph::Key => {
                        let Frame::Str { key: Some(k), .. } = f else { return false };
                        *cur = match k {
                            Key::Closed { alive, pos } => match alive.iter().find(|&&i| n.props[i as usize].raw.len() == pos as usize) {
                                Some(&i) => Cur::Prop(i),
                                None => return false,
                            },
                            Key::Open { h } => match n.props.iter().position(|p| p.hash == h) {
                                Some(i) if used[i] || n.props[i].node.is_none() => return false,
                                Some(i) => Cur::Prop(i as u16),
                                None if extras.contains(&h) || n.extra.is_none() => return false,
                                None => { extras.push(h); Cur::Extra }
                            },
                        };
                        *ph = Ph::Colon;
                        true
                    }
                    Ph::Val => {
                        if let Cur::Prop(i) = *cur { used[i as usize] = true; }
                        *cur = Cur::None;
                        *ph = Ph::After;
                        true
                    }
                    _ => false,
                }
            }
            Some(Frame::Arr { ph, count, ws, .. }) => { *count += 1; *ph = Ph::After; *ws = 0; true }
            _ => false,
        }
    }

    /// The cache key: equal keys give equal masks. Inside a string whose length bounds cannot bind
    /// within one token (`slack` chars: the longest token), the exact count does not matter.
    fn key(&self, g: &Grammar, slack: u32) -> State {
        let mut k = self.clone();
        if let Frame::Str { node, key: None, chars, .. } = &mut k.top {
            let n = &g.nodes[*node as usize];
            // (a pattern's remaining distance bounds the count too, so its strings keep it)
            if n.pattern.is_none() && *chars >= n.min_len && n.max_len.is_none_or(|m| m.saturating_sub(*chars) > slack) { *chars = u32::MAX; }
        }
        k
    }

    /// Advance by one output byte. False: no accepted value continues this way (the state is then
    /// garbage; callers advance a clone).
    pub fn feed(&mut self, g: &Grammar, b: u8) -> bool {
        loop {
            let top = &mut self.top;
            match top {
                Frame::Root { .. } => return false,
                Frame::Value { node, ws } => {
                    let n = &g.nodes[*node as usize];
                    if is_ws(b) { if *ws >= WS_MAX { return false; } *ws += 1; return true; }
                    if let Some(l) = &n.lit {
                        *top = Frame::Lit { node: *node, pos: 0, lo: 0, hi: l.len() as u32 };
                        continue;
                    }
                    let node = *node;
                    let t = n.types;
                    *top = match b {
                        b'"' if t & T_STR != 0 => Frame::Str { node, key: None, chars: 0, esc: Esc::No, utf8: NO_UTF8, dfa: n.pattern.map(|p| g.patterns[p].start) },
                        b'{' if t & T_OBJ != 0 => Frame::Obj { node, ph: Ph::Open, used: vec![false; n.props.len()], extras: Vec::new(), cur: Cur::None, ws: 0 },
                        b'[' if t & T_ARR != 0 => Frame::Arr { node, ph: Ph::Open, count: 0, ws: 0 },
                        b't' if t & T_BOOL != 0 => Frame::Kw { word: b"true", pos: 1 },
                        b'f' if t & T_BOOL != 0 => Frame::Kw { word: b"false", pos: 1 },
                        b'n' if t & T_NULL != 0 => Frame::Kw { word: b"null", pos: 1 },
                        b'-' | b'0'..=b'9' if t & (T_NUM | T_INT) != 0 => { *top = Frame::Num { node, ph: Num::Start, neg: false, mag: None, digits: 0 }; continue; }
                        _ => return false,
                    };
                    return true;
                }
                Frame::Kw { word, pos } => {
                    if word[*pos as usize] != b { return false; }
                    *pos += 1;
                    if *pos as usize == word.len() { return self.pop(g); }
                    return true;
                }
                Frame::Lit { node, pos, lo, hi } => {
                    let l = g.nodes[*node as usize].lit.as_ref().unwrap();
                    let p = *pos as usize;
                    // the range shares bytes 0..p; sorted, so its byte at p rises (a shorter value first)
                    let r = &l[*lo as usize..*hi as usize];
                    let a = r.partition_point(|x| x.get(p).copied().is_none_or(|c| c < b));
                    let z = r.partition_point(|x| x.get(p).copied().is_none_or(|c| c <= b));
                    if a == z {
                        // a complete literal (a number) ends at the first byte that cannot extend it
                        if r[0].len() == p { if !self.pop(g) { return false; } continue; }
                        return false;
                    }
                    *hi = *lo + z as u32;
                    *lo += a as u32;
                    *pos += 1;
                    if *hi == *lo + 1 && l[*lo as usize].len() == p + 1 { return self.pop(g); }
                    return true;
                }
                Frame::Num { node, ph, neg, mag, digits } => {
                    let n = &g.nodes[*node as usize];
                    let int_only = n.types & T_NUM == 0;
                    let digit = b.is_ascii_digit();
                    let next = match (*ph, b) {
                        (Num::Start, b'-') => Some(Num::Sign),
                        (Num::Start | Num::Sign, b'0') => Some(Num::Zero),
                        (Num::Start | Num::Sign | Num::Int, _) if digit => Some(Num::Int),
                        (Num::Zero | Num::Int, b'.') if !int_only => Some(Num::Dot),
                        (Num::Zero | Num::Int | Num::Frac, b'e' | b'E') if !int_only => Some(Num::E),
                        (Num::Dot | Num::Frac, _) if digit => Some(Num::Frac),
                        (Num::E, b'+' | b'-') => Some(Num::ESign),
                        (Num::E | Num::ESign | Num::Exp, _) if digit => Some(Num::Exp),
                        _ => None,
                    };
                    // numbers stay finite as f64 (serde_json refuses others): at most INT_DIGITS
                    // integer digits and EXP_DIGITS exponent digits
                    let next = match next {
                        Some(nx) if nx != *ph => { *digits = 0; Some(nx) }
                        x => x,
                    };
                    let next = next.filter(|nx| !digit || match nx { Num::Int => *digits < INT_DIGITS, Num::Exp => *digits < EXP_DIGITS, _ => true });
                    if next.is_some() && digit { *digits = digits.saturating_add(1); }
                    match next {
                        Some(nx) => {
                            if n.bounded() {
                                // integers only (compile refuses bounds on other numbers)
                                if b == b'-' { *neg = true; } else { *mag = Some(mag.unwrap_or(0).saturating_mul(10).saturating_add((b - b'0') as i128)); }
                                if !int_viable(*neg, *mag, nx == Num::Int || nx == Num::Sign, n.lo, n.hi) { return false; }
                            }
                            *ph = nx;
                            return true;
                        }
                        None => {
                            let f = top.clone();
                            if !self.terminal(g, &f) || !self.pop(g) { return false; }
                            continue;
                        }
                    }
                }
                Frame::Str { node, key, chars, esc, utf8, dfa } => {
                    let n = &g.nodes[*node as usize];
                    // a key of a closed object: the canonical bytes of a declared, unused key
                    if let Some(Key::Closed { alive, pos }) = key {
                        let p = *pos as usize;
                        // a '"' in canonical key bytes is always escaped, so a quote that continues a
                        // candidate is content and a quote that ends one is the closer, never both
                        if b == b'"' && !alive.iter().any(|&i| n.props[i as usize].raw.get(p) == Some(&b)) {
                            return alive.iter().any(|&i| n.props[i as usize].raw.len() == p) && self.pop(g);
                        }
                        alive.retain(|&i| n.props[i as usize].raw.get(p) == Some(&b));
                        *pos += 1;
                        return !alive.is_empty();
                    }
                    let mut ch: Option<u32> = None;
                    match *esc {
                        Esc::Slash => {
                            ch = Some(match b { b'"' => 0x22, b'\\' => 0x5C, b'/' => 0x2F, b'b' => 8, b'f' => 12, b'n' => 10, b'r' => 13, b't' => 9,
                                b'u' => { *esc = Esc::U(0, 0); return true; } _ => return false });
                            *esc = Esc::No;
                        }
                        Esc::U(k, acc) => {
                            let Some(h) = (b as char).to_digit(16) else { return false };
                            let acc = acc * 16 + h;
                            // in a pattern string \u writes only a control character (every other one is
                            // written raw), so the last digit can be checked against the pattern here
                            if let Some(st) = *dfa {
                                if (k < 2 && h != 0) || (k == 2 && h > 1) { return false; }
                                if k == 2 && !(0..16).any(|x| g.fits(n, g.patterns[n.pattern.unwrap()].dfa.next_state(st, (acc * 16 + x) as u8), *chars + 1)) { return false; }
                            }
                            // a surrogate is refused at its second digit, before it can strand the string
                            if k == 1 && (0xD8..=0xDF).contains(&acc) { return false; }
                            if k == 3 { ch = Some(acc); *esc = Esc::No; } else { *esc = Esc::U(k + 1, acc); return true; }
                        }
                        Esc::No if utf8.need > 0 => {
                            if b < utf8.lo || b > utf8.hi { return false; }
                            if let Some(st) = dfa.as_mut() { *st = g.patterns[n.pattern.unwrap()].dfa.next_state(*st, b); if !g.fits(n, *st, *chars + 1) { return false; } }
                            utf8.cp = (utf8.cp << 6) | (b & 0x3F) as u32;
                            utf8.need -= 1;
                            utf8.lo = 0x80;
                            utf8.hi = 0xBF;
                            if utf8.need > 0 { return true; }
                            ch = Some(utf8.cp);
                        }
                        Esc::No => match b {
                            b'"' => {
                                let ok = match key {
                                    Some(_) => true,
                                    None => n.min_len <= *chars && dfa.is_none_or(|s| { let d = &g.patterns[n.pattern.unwrap()].dfa; d.is_match_state(d.next_eoi_state(s)) }),
                                };
                                return ok && self.pop(g);
                            }
                            // an escape starts a character: refuse it when none may follow
                            b'\\' => {
                                *esc = Esc::Slash;
                                if key.is_some() { return true; }
                                if n.max_len.is_some_and(|m| *chars >= m) { return false; }
                                // in a pattern string some escaped character must fit: a short escape or a
                                // control character
                                return dfa.is_none_or(|st| { let d = &g.patterns[n.pattern.unwrap()].dfa;
                                    [0x22u8, 0x5C, 0x2F].into_iter().chain(0..0x20).any(|x| g.fits(n, d.next_state(st, x), *chars + 1)) });
                            }
                            0..=0x1F => return false,
                            0x20..=0x7F => ch = Some(b as u32),
                            0xC2..=0xDF => { *utf8 = Utf8 { need: 1, cp: (b & 0x1F) as u32, lo: 0x80, hi: 0xBF }; }
                            0xE0..=0xEF => { *utf8 = Utf8 { need: 2, cp: (b & 0x0F) as u32, lo: if b == 0xE0 { 0xA0 } else { 0x80 }, hi: if b == 0xED { 0x9F } else { 0xBF } }; }
                            0xF0..=0xF4 => { *utf8 = Utf8 { need: 3, cp: (b & 0x07) as u32, lo: if b == 0xF0 { 0x90 } else { 0x80 }, hi: if b == 0xF4 { 0x8F } else { 0xBF } }; }
                            _ => return false,
                        },
                    }
                    let Some(c) = ch else {
                        // a lead byte: refuse it now when no character may follow; the pattern's DFA
                        // reads raw UTF-8 byte by byte, so a dead prefix is refused at its first byte
                        if let Some(st) = dfa.as_mut() { *st = g.patterns[n.pattern.unwrap()].dfa.next_state(*st, b); if !g.fits(n, *st, *chars + 1) { return false; } }
                        return key.is_some() || n.max_len.is_none_or(|m| *chars < m);
                    };
                    let multi = utf8.need == 0 && b >= 0x80;
                    let Some(c) = char::from_u32(c) else { return false };
                    match key {
                        Some(Key::Open { h }) => *h = fnv(*h, c),
                        Some(Key::Closed { .. }) => unreachable!(),
                        None if n.tracks_str() => {
                            if n.max_len.is_some_and(|m| *chars >= m) { return false; }
                            *chars += 1;
                            // a multi-byte character's bytes are already in the DFA
                            if let (Some(s), false) = (dfa.as_mut(), multi) {
                                let d = &g.patterns[n.pattern.unwrap()].dfa;
                                let mut buf = [0u8; 4];
                                for &x in c.encode_utf8(&mut buf).as_bytes() { *s = d.next_state(*s, x); }
                            }
                            if let Some(s) = *dfa && !g.fits(n, s, *chars) { return false; }
                        }
                        None => {}
                    }
                    return true;
                }
                Frame::Obj { node, ph, used, cur, ws, .. } => {
                    let n = &g.nodes[*node as usize];
                    let can_key = n.extra.is_some() || n.props.iter().enumerate().any(|(i, p)| !used[i] && p.node.is_some());
                    let can_close = n.props.iter().enumerate().all(|(i, p)| !p.required || used[i]);
                    if is_ws(b) && matches!(ph, Ph::Open | Ph::Comma | Ph::Colon | Ph::After) {
                        if *ws >= WS_MAX { return false; }
                        *ws += 1;
                        return true;
                    }
                    match (*ph, b) {
                        (Ph::Open | Ph::Comma, b'"') if can_key => {
                            let key = if n.extra.is_some() { Key::Open { h: FNV0 } }
                                else { Key::Closed { alive: (0..n.props.len()).filter(|&i| !used[i] && n.props[i].node.is_some()).map(|i| i as u16).collect(), pos: 0 } };
                            *ph = Ph::Key;
                            let node = *node;
                            self.push(Frame::Str { node, key: Some(key), chars: 0, esc: Esc::No, utf8: NO_UTF8, dfa: None });
                            return true;
                        }
                        (Ph::Open | Ph::After, b'}') if can_close => return self.pop(g),
                        (Ph::After, b',') if can_key => { *ph = Ph::Comma; *ws = 0; return true; }
                        (Ph::Colon, b':') => {
                            let v = match *cur { Cur::Prop(i) => n.props[i as usize].node.unwrap(), Cur::Extra => n.extra.unwrap(), Cur::None => return false };
                            *ph = Ph::Val;
                            self.push(Frame::Value { node: v, ws: 0 });
                            return true;
                        }
                        _ => return false,
                    }
                }
                Frame::Arr { node, ph, count, ws } => {
                    let n = &g.nodes[*node as usize];
                    let more = n.max_items.is_none_or(|m| *count < m);
                    if is_ws(b) && matches!(ph, Ph::Open | Ph::After) {
                        if *ws >= WS_MAX { return false; }
                        *ws += 1;
                        return true;
                    }
                    match (*ph, b) {
                        (Ph::Open | Ph::After, b']') if *count >= n.min_items => return self.pop(g),
                        (Ph::After, b',') if more => { *ph = Ph::Val; let it = n.items; self.push(Frame::Value { node: it, ws: 0 }); return true; }
                        (Ph::Open, _) if more => { *ph = Ph::Val; let it = n.items; self.push(Frame::Value { node: it, ws: WS_MAX }); continue; }
                        _ => return false,
                    }
                }
            }
        }
    }
}

// --------------------------------------------------------------------------------------------- vocab

/// The vocabulary as bytes, in a trie (edges grouped per node), for mask walks.
pub struct Vocab {
    n: usize,
    /// Token ids that end a generation (allowed exactly when the value may end).
    stop: Vec<u32>,
    /// node -> (first edge, edge count, first token, token count)
    nodes: Vec<(u32, u32, u32, u32)>,
    edges: Vec<(u8, u32)>,
    toks: Vec<u32>,
    bytes: Vec<Vec<u8>>,
    /// The longest token in bytes (so in characters at most).
    longest: u32,
}

/// GPT-2's byte-level alphabet: the char each byte is written as in a byte-level BPE vocabulary.
fn byte_level_inverse() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut k = 0;
    for b in 0..256u32 { if !bs.contains(&b) { bs.push(b); cs.push(256 + k); k += 1; } }
    bs.into_iter().zip(cs).map(|(b, c)| (char::from_u32(c).unwrap(), b as u8)).collect()
}

impl Vocab {
    /// The byte strings of a byte-level BPE tokenizer's ids. Added (special) tokens get no bytes:
    /// they are never allowed inside a constrained value. `stop` are the end tokens.
    pub fn from_tokenizer(t: &tokenizers::Tokenizer, stop: &[u32]) -> Result<Vocab, String> {
        let inv = byte_level_inverse();
        let added = t.get_added_tokens_decoder();
        let n = t.get_vocab_size(true);
        let mut bytes = vec![Vec::new(); n];
        for (s, id) in t.get_vocab(true) {
            if added.contains_key(&id) || id as usize >= n { continue; }
            bytes[id as usize] = s.chars().map(|c| inv.get(&c).copied().ok_or(format!("token {id}: {c:?} is not byte-level"))).collect::<Result<_, _>>()?;
        }
        Ok(Vocab::from_bytes(bytes, stop))
    }

    /// From raw token bytes (empty: never allowed).
    pub fn from_bytes(bytes: Vec<Vec<u8>>, stop: &[u32]) -> Vocab {
        let mut order: Vec<u32> = (0..bytes.len() as u32).filter(|&i| !bytes[i as usize].is_empty()).collect();
        order.sort_by(|&a, &b| bytes[a as usize].cmp(&bytes[b as usize]));
        let mut v = Vocab { n: bytes.len(), stop: stop.to_vec(), nodes: Vec::new(), edges: Vec::new(), toks: Vec::new(), bytes: Vec::new(), longest: bytes.iter().map(Vec::len).max().unwrap_or(0) as u32 };
        v.build(&bytes, &order, 0);
        v.bytes = bytes;
        v
    }

    fn build(&mut self, bytes: &[Vec<u8>], ids: &[u32], depth: usize) -> u32 {
        let me = self.nodes.len();
        self.nodes.push((0, 0, 0, 0));
        let ends = ids.iter().take_while(|&&i| bytes[i as usize].len() == depth).count();
        let t0 = self.toks.len() as u32;
        self.toks.extend_from_slice(&ids[..ends]);
        let mut kids = Vec::new();
        let mut rest = &ids[ends..];
        while let Some(&first) = rest.first() {
            let b = bytes[first as usize][depth];
            let k = rest.iter().take_while(|&&i| bytes[i as usize][depth] == b).count();
            kids.push((b, self.build(bytes, &rest[..k], depth + 1)));
            rest = &rest[k..];
        }
        let e0 = self.edges.len() as u32;
        self.edges.extend_from_slice(&kids);
        self.nodes[me] = (e0, kids.len() as u32, t0, ends as u32);
        me as u32
    }

    pub fn len(&self) -> usize { self.n }
    pub fn is_empty(&self) -> bool { self.n == 0 }
    pub fn bytes(&self, id: u32) -> &[u8] { self.bytes.get(id as usize).map(Vec::as_slice).unwrap_or(&[]) }
    pub fn is_stop(&self, id: u32) -> bool { self.stop.contains(&id) }
}

/// Allowed token ids, one bit each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mask(Vec<u64>);

impl Mask {
    fn new(n: usize) -> Mask { Mask(vec![0; n.div_ceil(64)]) }
    fn set(&mut self, i: u32) { self.0[i as usize / 64] |= 1 << (i % 64); }
    pub fn allows(&self, i: u32) -> bool { self.0.get(i as usize / 64).is_some_and(|w| w >> (i % 64) & 1 == 1) }
    pub fn count(&self) -> usize { self.0.iter().map(|w| w.count_ones() as usize).sum() }
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().enumerate().flat_map(|(k, &w)| (0..64).filter(move |b| w >> b & 1 == 1).map(move |b| (k * 64 + b) as u32))
    }
}

/// One constrained generation: the grammar, the automaton's state, and the masks it has needed.
pub struct Matcher {
    g: Arc<Grammar>,
    state: State,
    cache: HashMap<State, Arc<Mask>>,
    /// Masks computed (cache misses) and served from the cache.
    pub walks: usize,
    pub hits: usize,
}

impl Matcher {
    pub fn new(g: Arc<Grammar>) -> Matcher { let state = State::new(&g); Matcher { g, state, cache: HashMap::new(), walks: 0, hits: 0 } }

    /// The value is complete and cannot be extended: the generation is over.
    pub fn closed(&self) -> bool { self.state.closed() }

    /// The tokens that keep the output a prefix of an accepted value (and the end tokens when the
    /// value may end here). Err when none does: the schema is unsatisfiable from here.
    pub fn mask(&mut self, v: &Vocab) -> Result<Arc<Mask>, String> {
        let key = self.state.key(&self.g, v.longest);
        if let Some(m) = self.cache.get(&key) { self.hits += 1; return Ok(m.clone()); }
        let mut m = Mask::new(v.n);
        if self.state.can_end(&self.g) { for &s in &v.stop { if (s as usize) < v.n { m.set(s); } } }
        walk(&self.g, v, 0, &self.state, &mut m);
        if m.count() == 0 { return Err(format!("no token continues a value the schema accepts (state {:?})", &self.state.top)); }
        self.walks += 1;
        if self.cache.len() >= MASK_CACHE { self.cache.clear(); }
        let m = Arc::new(m);
        self.cache.insert(key, m.clone());
        Ok(m)
    }

    /// Advance by a chosen token. False when the token does not fit (a caller bug: tokens come from
    /// the mask), and the state is unchanged.
    pub fn advance(&mut self, v: &Vocab, id: u32) -> bool {
        if v.is_stop(id) { return self.state.can_end(&self.g); }
        let b = v.bytes(id);
        if b.is_empty() { return false; }
        let mut s = self.state.clone();
        if !b.iter().all(|&x| s.feed(&self.g, x)) { return false; }
        self.state = s;
        true
    }

    /// Whether `text` is accepted from the start state, byte by byte (tests).
    pub fn accepts(g: &Arc<Grammar>, text: &[u8]) -> bool {
        let mut s = State::new(g);
        text.iter().all(|&b| s.feed(g, b)) && s.can_end(g)
    }
}

fn walk(g: &Grammar, v: &Vocab, node: u32, st: &State, m: &mut Mask) {
    let (e0, ne, _, _) = v.nodes[node as usize];
    for &(b, child) in &v.edges[e0 as usize..(e0 + ne) as usize] {
        let mut s = st.clone();
        if !s.feed(g, b) { continue; }
        let (_, kids, t0, nt) = v.nodes[child as usize];
        for &t in &v.toks[t0 as usize..(t0 + nt) as usize] { m.set(t); }
        if kids > 0 { walk(g, v, child, &s, m); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn g(s: Value) -> Arc<Grammar> { Arc::new(Grammar::compile(&s).unwrap()) }
    fn ok(s: &Arc<Grammar>, t: &str) -> bool { Matcher::accepts(s, t.as_bytes()) }

    #[test]
    fn accepts_exactly_the_schema() {
        let s = g(json!({"type": "object", "properties": {"query": {"type": "string"}, "n": {"type": "integer", "minimum": 1, "maximum": 50}},
            "required": ["query"], "additionalProperties": false}));
        assert!(ok(&s, r#"{"query": "dns"}"#));
        assert!(ok(&s, r#"{"n":7,"query":"a\"b\u00e9"}"#));
        assert!(!ok(&s, r#"{"n": 7}"#), "required");
        assert!(!ok(&s, r#"{"query": "a", "x": 1}"#), "closed");
        assert!(!ok(&s, r#"{"query": "a", "query": "b"}"#), "repeated key");
        assert!(!ok(&s, r#"{"query": "a", "n": 51}"#), "maximum");
        assert!(!ok(&s, r#"{"query": "a", "n": 0}"#), "minimum");
        assert!(!ok(&s, r#"{"query": "a", "n": 1.5}"#), "integer");
        assert!(!ok(&s, "{\"query\": \"a\nb\"}"), "raw control character");
        assert!(!ok(&s, r#"{"query":     "a"}"#), "whitespace bounded");
        let e = g(json!({"type": "string", "enum": ["bug", "friction", "feature"]}));
        assert!(ok(&e, r#""bug""#) && !ok(&e, r#""bugs""#) && !ok(&e, r#""b""#));
        let p = g(json!({"type": "string", "pattern": "^\\S+(?:\\s+\\S+){0,2}$", "maxLength": 40}));
        assert!(ok(&p, r#""billing""#) && ok(&p, r#""account access""#) && !ok(&p, r#""a b c d""#) && !ok(&p, r#"" lead""#) && !ok(&p, r#""""#));
        let d = g(json!({"type": "string", "pattern": "\\d"}));
        assert!(ok(&d, r#""x7""#) && !ok(&d, "\"\u{0663}\""), "ECMA \\d is ASCII, unanchored");
        let a = g(json!({"type": "array", "items": {"type": "boolean"}, "minItems": 1, "maxItems": 2}));
        assert!(ok(&a, "[true]") && ok(&a, "[true, false]") && !ok(&a, "[]") && !ok(&a, "[true,true,true]"));
        let any = g(json!(true));
        for t in [r#"{"a":[1,-2.5e3,{"b":null}],"c":"\ud7ff"}"#, "-0", "[]", "\"x\"", "true"] { assert!(ok(&any, t), "{t}"); }
        assert!(!ok(&any, r#""\ud83d\ude00""#), "surrogate escapes are refused (raw UTF-8 instead)");
        assert!(ok(&any, "\"\u{1F600}\""));
        let neg = g(json!({"type": "integer", "minimum": -20, "maximum": -3}));
        assert!(ok(&neg, "-3") && ok(&neg, "-20") && !ok(&neg, "-21") && !ok(&neg, "-2") && !ok(&neg, "0") && !ok(&neg, "-0"));
    }

    #[test]
    fn refuses_what_it_cannot_enforce() {
        for s in [json!({"anyOf": [{"type": "string"}]}), json!({"$ref": "#/x"}), json!({"type": "number", "minimum": 0}),
            json!({"type": "array", "uniqueItems": true}), json!({"type": "string", "pattern": "(?=a)"}), json!(false),
            json!({"type": "object", "required": ["a"], "additionalProperties": false})] {
            assert!(Grammar::compile(&s).is_err(), "{s}");
        }
        assert!(Grammar::compile(&json!({"type": "string", "format": "uri", "description": "x", "title": "t"})).is_ok(), "annotations pass");
    }

    #[test]
    fn integer_viability() {
        assert!(int_viable(false, Some(4), true, Some(10), Some(49)));
        assert!(!int_viable(false, Some(5), true, Some(10), Some(49)));
        assert!(!int_viable(false, Some(5), false, Some(10), Some(49)));
        assert!(int_viable(true, None, true, Some(-5), Some(-1)));
        assert!(!int_viable(true, None, true, Some(1), None));
        assert!(int_viable(true, None, true, Some(0), Some(0)), "-0");
    }

    /// The trie walk allows exactly the tokens a byte-by-byte check allows.
    #[test]
    fn mask_equals_brute_force() {
        let toks: Vec<Vec<u8>> = ["{", "}", "\"", "\":", "\": \"", "a", "ab", "query", "\"query", "\"}", " ", "  ", "1", "12", "-", "\\", "\\u", "00e9", "é", "\u{1F600}", ",", "[", "]", "true", "tr", "null", "n"]
            .iter().map(|s| s.as_bytes().to_vec()).chain([vec![0xF0], vec![0x9F, 0x98], vec![0x80]]).chain([Vec::new()]).collect();
        let v = Vocab::from_bytes(toks.clone(), &[toks.len() as u32 - 1]);
        let s = g(json!({"type": "object", "properties": {"query": {"type": "string", "maxLength": 3}, "n": {"type": "integer", "maximum": 15}}, "additionalProperties": false}));
        let mut m = Matcher::new(s.clone());
        let path = ["{", "\"query", "\":", " ", "\"", "é", "\\u", "00e9", "\"", ",", "\"", "n", "\":", "1", "}"];
        for p in path {
            let mask = m.mask(&v).unwrap();
            for (i, t) in toks.iter().enumerate() {
                let mut st = m.state.clone();
                let brute = if t.is_empty() { st.can_end(&s) } else { t.iter().all(|&b| st.feed(&s, b)) };
                assert_eq!(mask.allows(i as u32), brute, "token {:?} after {:?}", String::from_utf8_lossy(t), m.state);
            }
            let id = toks.iter().position(|t| t == p.as_bytes()).unwrap() as u32;
            assert!(m.advance(&v, id), "{p}");
        }
        assert!(m.closed());
    }
}

#[cfg(test)]
mod adv {
    use super::*;
    use serde_json::json;
    fn g(s: Value) -> Arc<Grammar> { Arc::new(Grammar::compile(&s).unwrap()) }
    fn bytes_vocab() -> Vocab { let mut t: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect(); t.push(Vec::new()); Vocab::from_bytes(t, &[256]) }
    /// Ok also when the schema is refused at compile: then no run can dead-end.
    fn after(s: Value, path: &[u8]) -> Result<usize, String> {
        let v = bytes_vocab();
        let Ok(gr) = Grammar::compile(&s) else { return Ok(0) };
        let mut m = Matcher::new(Arc::new(gr));
        for &b in path { let mk = m.mask(&v)?; assert!(mk.allows(b as u32), "byte {:?} not allowed", b as char); assert!(m.advance(&v, b as u32)); }
        m.mask(&v).map(|k| k.count())
    }
    fn valid(s: &Value, text: &str) -> bool { let v: Value = serde_json::from_str(text).unwrap(); jsonschema::validator_for(s).unwrap().is_valid(&v) }

    #[test] fn dead_end_integer_min_beyond_20_digits() {
        assert!(Grammar::compile(&json!({"type": "integer", "minimum": 1e25})).is_err(), "a float bound past 2^53 is refused");
        let r = after(json!({"type": "integer", "minimum": 1e25}), b"10000000000000000000");
        assert!(r.is_ok(), "dead end: {r:?}");
    }
    #[test] fn dead_end_pattern_vs_maxlength() {
        let r = after(json!({"type": "string", "pattern": "^ab$", "maxLength": 1}), b"\"");
        assert!(r.is_ok(), "dead end: {r:?}");
        // sonnet: a model that keeps typing letters
        let r = after(json!({"type":"string","pattern":"^[a-z]+@[a-z]+$","maxLength":10}), b"\"aaaaaaaa");
        assert_eq!(r, Ok(1), "only '@' is left");
        assert!(Grammar::compile(&json!({"type":"string","minLength":3,"pattern":"x"})).is_err(), "minLength beside pattern is refused");
    }
    #[test] fn key_with_quote() {
        let s = json!({"type":"object","properties":{"a\"b":{"type":"null"}},"required":["a\"b"],"additionalProperties":false});
        assert!(after(s.clone(), br#"{"a\"b":null"#).is_ok());
        assert!(Matcher::accepts(&g(s), br#"{"a\"b":null}"#));
    }
    #[test] fn pattern_needs_control_char() {
        let s = json!({"type": "string", "pattern": "^\\x01$"});
        assert!(after(s.clone(), b"\"\\u000").is_ok());
        assert!(Matcher::accepts(&g(s.clone()), br#""\u0001""#) && valid(&s, r#""\u0001""#));
        assert!(!Matcher::accepts(&g(json!({"type": "string", "pattern": "x"})), br#""\u0078""#), "\\u writes only control characters in a pattern string");
    }
    #[test] fn big_enum_prefixes() {
        let s = g(json!({"enum": [1, 10, 100, "a", "ab"]}));
        for t in ["1", "10", "100", "\"a\"", "\"ab\""] { assert!(Matcher::accepts(&s, t.as_bytes()), "{t}"); }
        for t in ["1000", "0", "\"abc\"", "\"\""] { assert!(!Matcher::accepts(&s, t.as_bytes()), "{t}"); }
    }
    #[test] fn ecma_s_excludes_nel() {
        let s = json!({"type": "string", "pattern": "^\\s$"});
        let t = "\"\u{85}\"";
        assert!(!(Matcher::accepts(&g(s.clone()), t.as_bytes())), "matcher accepts U+0085 for ^\\s$; jsonschema says valid={}", valid(&s, t));
    }
    #[test] fn ecma_dot_excludes_cr() {
        let s = json!({"type": "string", "pattern": "^.$"});
        let t = "\"\\r\"";
        assert!(!(Matcher::accepts(&g(s.clone()), t.as_bytes())), "matcher accepts \\r for ^.$; jsonschema says valid={}", valid(&s, t));
    }
    #[test] fn big_minimum_rounded() {
        let s: Value = serde_json::from_str(r#"{"type": "integer", "minimum": 9007199254740993}"#).unwrap();
        let t = "9007199254740992";
        assert!(!Matcher::accepts(&g(s.clone()), t.as_bytes()), "matcher accepts {t} < minimum 9007199254740993; jsonschema valid={}", valid(&s, t));
    }
    #[test] #[ignore] fn mask_time_big_enum() {
        let dir = std::env::var("GRANITE_LM_DIR").unwrap();
        let t = tokenizers::Tokenizer::from_file(format!("{dir}/tokenizer.json")).unwrap();
        let v = Vocab::from_tokenizer(&t, &[]).unwrap();
        let vals: Vec<Value> = (0..60000).map(|i| json!(format!("v{i:05}"))).collect();
        let g = Arc::new(Grammar::compile(&json!({"enum": vals})).unwrap());
        let mut m = Matcher::new(g);
        let mut worst = 0f64;
        for _ in 0..4 {
            let t0 = std::time::Instant::now();
            let mk = m.mask(&v).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            worst = worst.max(ms);
            let id = mk.ids().next().unwrap();
            eprintln!("mask {ms:.1} ms, {} allowed", mk.count());
            assert!(m.advance(&v, id));
        }
        assert!(worst < 50.0, "worst mask {worst:.1} ms over HARD_SLICE_MS 50");
    }
}
