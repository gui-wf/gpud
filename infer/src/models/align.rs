//! whisperx forced alignment on the host (whisperx 3.7.4 `alignment.align`, the lab's call:
//! `return_char_alignments=False`, `interpolate_method="nearest"`, a language with spaces), exact.
//!
//! Every step reproduces the reference's arithmetic, not only its algorithm, so the result is bit-equal
//! when fed the same emissions (T3 checks it on the canary set against whisperx's own output):
//! - text cleaning per code point (Python `str.lower`, `strip` whitespace), wildcard `*` for unknown chars;
//! - the trellis in f32 (torch semantics), its first column a cumsum accumulated in f64 and cast to f32
//!   (torch's CPU cumsum accumulates float in double: MEASURED, equal on 5000 random values);
//! - `backtrack_beam` with beam width 2: Python's stable sort (reverse=True keeps equal scores in
//!   order), infinite scores skipped, point scores `exp` in f32;
//! - `merge_repeats` mean as a sequential f64 sum (Python 3.11 `sum`), with the lab's trimmed char
//!   tails (spans end at the last frame the char beats the blank; within a word only heard dictionary
//!   chars carry times), which the reference applies the same way;
//! - character times `round(x, 3)` with Python's correctly rounded `round`; word score through pandas'
//!   `mean` (numpy pairwise sum with NaN filled by 0, divided by the count) and numpy's `round`
//!   (rint(x * 1000) / 1000);
//! - sentence grouping by the caller's punkt spans (inclusive end, as whisperx's `.loc` slice), the
//!   pandas `interpolate(method="nearest")` (scipy rounds half-integers down) + ffill + bfill, and the
//!   `groupby(["start", "end"])` merge (sorted keys, NaN keys dropped, texts joined by spaces).
//!
//! The sentence spans are an input: they come from nltk punkt (english.pickle) on the segment text,
//! which the caller computes (the lab client does it in Python with the same nltk call).

use std::collections::BTreeMap;

pub const SR: f64 = 16000.0;

#[derive(Clone, Debug)]
pub struct SegIn { pub start: f64, pub end: f64, pub text: String }

#[derive(Clone, Debug, PartialEq)]
pub struct Word { pub word: String, pub start: Option<f64>, pub end: Option<f64>, pub score: Option<f64> }

#[derive(Clone, Debug, PartialEq)]
pub struct SegOut { pub text: String, pub start: f64, pub end: f64, pub words: Vec<Word> }

#[derive(Clone, Debug, PartialEq)]
pub struct Aligned { pub segments: Vec<SegOut>, pub word_segments: Vec<Word> }

#[derive(Debug, thiserror::Error)]
pub enum AlignError {
    /// whisperx raises here (ZeroDivisionError for a one-frame emission); the lab then keeps the raw
    /// segments for the whole file.
    #[error("segment {0}: whisperx raises ({1})")]
    Raises(usize, &'static str),
    #[error("segment {0}: emissions missing or malformed")]
    Emissions(usize),
}

/// The CTC dictionary as whisperx builds it: `{char.lower(): code}` over the tokenizer vocab.
pub type Dict = BTreeMap<String, i64>;

/// Load `vocab.json` as whisperx does (keys lowercased; later keys win on a collision, in file order).
pub fn dict_from_vocab(json: &str) -> Result<Dict, String> {
    // serde_json's map is sorted, so read pairs in file order by hand-parsing the flat object
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let obj = v.as_object().ok_or("vocab is not an object")?;
    let mut d = Dict::new();
    let mut keys: Vec<(&String, i64)> = obj.iter().map(|(k, x)| (k, x.as_i64().unwrap_or(-1))).collect();
    // file order == ascending id for HF vocabularies; collisions resolve to the later (higher) id
    keys.sort_by_key(|(_, id)| *id);
    for (k, id) in keys { d.insert(py_lower(k), id); }
    Ok(d)
}

/// torchaudio WAV2VEC2_ASR_BASE_960H's labels (`bundle.get_labels()`), the en aligner's vocabulary.
pub const EN_LABELS: [&str; 29] = ["-", "|", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D", "L", "U", "M", "W", "C", "F", "G", "Y", "P", "B", "V", "K", "'", "X", "J", "Q", "Z"];

/// whisperx's dictionary for a torchaudio bundle: `{c.lower(): i for i, c in enumerate(labels)}`.
pub fn dict_from_labels(labels: &[&str]) -> Dict {
    labels.iter().enumerate().map(|(i, c)| (py_lower(c), i as i64)).collect()
}

fn py_isspace(c: char) -> bool { c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) }
fn py_lower(s: &str) -> String { s.chars().flat_map(|c| c.to_lowercase()).collect() }
fn py_strip(s: &[char]) -> String {
    let a = s.iter().position(|c| !py_isspace(*c));
    match a { None => String::new(), Some(a) => { let b = s.iter().rposition(|c| !py_isspace(*c)).unwrap(); s[a..=b].iter().collect() } }
}

fn blank_id(d: &Dict) -> i64 {
    // whisperx: the last of '[pad]' / '<pad>' found in dict order, else 0
    let mut b = 0;
    for (k, v) in d { if k == "[pad]" || k == "<pad>" { b = *v; } }
    b
}

/// What a segment needs from the model, or why whisperx skips it.
#[derive(Clone, Debug)]
pub enum Prep {
    /// no character in the dictionary, or start beyond the audio: the segment is kept as it came
    Keep,
    /// samples [f1, f2) of the audio (Python slice semantics; padded to 400 by `wave`)
    Run { f1: usize, f2: usize, tokens: Vec<i64>, clean: Vec<char>, clean_cdx: Vec<usize> },
}

pub fn prepare(segs: &[SegIn], d: &Dict, n_samples: usize) -> Vec<Prep> {
    let max_duration = n_samples as f64 / SR;
    segs.iter().map(|s| {
        let text: Vec<char> = s.text.chars().collect();
        let n = text.len();
        let lead = text.iter().take_while(|c| py_isspace(**c)).count();
        let trail = if lead == n { n } else { text.iter().rev().take_while(|c| py_isspace(**c)).count() };
        let (mut clean, mut clean_cdx) = (Vec::new(), Vec::new());
        for (cdx, ch) in text.iter().enumerate() {
            let c = py_lower(&ch.to_string()).replace(' ', "|");
            if cdx < lead || (cdx as i64) > n as i64 - trail as i64 - 1 { continue; }
            if d.contains_key(&c) { clean.push(c); } else { clean.push("*".into()); }
            clean_cdx.push(cdx);
        }
        if clean.is_empty() || s.start >= max_duration { return Prep::Keep; }
        let clean: Vec<char> = clean.concat().chars().collect();
        let tokens = clean.iter().map(|c| *d.get(&c.to_string()).unwrap_or(&-1)).collect();
        let f1 = (s.start * SR) as i64;
        let f2 = (s.end * SR) as i64;
        let clamp = |i: i64| -> usize { if i < 0 { (n_samples as i64 + i).max(0) as usize } else { (i as usize).min(n_samples) } };
        let (a, b) = (clamp(f1), clamp(f2));
        Prep::Run { f1: a, f2: b.max(a), tokens, clean, clean_cdx }
    }).collect()
}

/// The model input whisperx feeds for samples [f1, f2): the slice, zero padded to 400 samples.
pub fn wave(audio: &[f32], f1: usize, f2: usize) -> Vec<f32> {
    let mut w = audio[f1..f2].to_vec();
    if w.len() < 400 { w.resize(400, 0.0); }
    w
}

/// One segment's emissions: log-probabilities, `frames` x `vocab`, f32 row-major.
#[derive(Clone, Debug)]
pub struct Emission { pub frames: usize, pub vocab: usize, pub data: Vec<f32> }
impl Emission { fn at(&self, t: usize, v: usize) -> f32 { self.data[t * self.vocab + v] } }

fn wildcard(e: &Emission, t: usize, tok: i64, blank: usize) -> f32 {
    if tok >= 0 { return e.at(t, tok as usize); }
    let mut m = f32::NEG_INFINITY;
    for v in 0..e.vocab {
        let x = if v == blank { f32::NEG_INFINITY } else { e.at(t, v) };
        // torch max: NaN propagates
        if x.is_nan() || m.is_nan() { m = f32::NAN; } else if x > m { m = x; }
    }
    m
}

fn tmax(a: f32, b: f32) -> f32 { if a.is_nan() || b.is_nan() { f32::NAN } else if a > b { a } else { b } }

/// `get_trellis`, f32, [frames, tokens] row-major.
pub fn trellis(e: &Emission, tokens: &[i64], blank: usize) -> Vec<f32> {
    let (nf, nt) = (e.frames, tokens.len());
    let mut tr = vec![0f32; nf * nt];
    let mut acc = 0f64;
    for t in 1..nf { acc += e.at(t, blank) as f64; tr[t * nt] = acc as f32; }
    for j in 1..nt { tr[j] = f32::NEG_INFINITY; }
    // trellis[-num_tokens + 1:, 0] = inf; with one token the slice is [-0:], every row
    let from = if nt == 1 { 0 } else { nf.saturating_sub(nt - 1) };
    for t in from..nf { tr[t * nt] = f32::INFINITY; }
    for t in 0..nf.saturating_sub(1) {
        let eb = e.at(t, blank);
        for j in 1..nt {
            let stay = tr[t * nt + j] + eb;
            let change = tr[t * nt + j - 1] + wildcard(e, t, tokens[j], blank);
            tr[(t + 1) * nt + j] = tmax(stay, change);
        }
    }
    tr
}

#[derive(Clone, Copy, Debug)]
struct Point { token: usize, time: usize, score: f64 }

fn pexp(x: f32) -> f64 { x.exp() as f64 }

/// `backtrack_beam(..., beam_width=2)`.
fn backtrack_beam(tr: &[f32], e: &Emission, tokens: &[i64], blank: usize, width: usize) -> Option<Vec<Point>> {
    let nt = tokens.len();
    let (t_end, j_end) = (e.frames - 1, nt - 1);
    struct Beam { j: usize, t: usize, score: f32, path: Vec<Point> }
    let mut beams = vec![Beam { j: j_end, t: t_end, score: tr[t_end * nt + j_end], path: vec![Point { token: j_end, time: t_end, score: pexp(e.at(t_end, blank)) }] }];
    while !beams.is_empty() && beams[0].j > 0 {
        let mut next: Vec<Beam> = Vec::new();
        for b in &beams {
            let (t, j) = (b.t, b.j);
            if t == 0 { continue; }
            let p_stay = e.at(t - 1, blank);
            let p_change = wildcard(e, t - 1, tokens[j], blank);
            let stay = tr[(t - 1) * nt + j];
            let change = if j > 0 { tr[(t - 1) * nt + j - 1] } else { f32::NEG_INFINITY };
            if !stay.is_infinite() {
                let mut p = b.path.clone();
                p.push(Point { token: j, time: t - 1, score: pexp(p_stay) });
                next.push(Beam { j, t: t - 1, score: stay, path: p });
            }
            if j > 0 && !change.is_infinite() {
                let mut p = b.path.clone();
                p.push(Point { token: j - 1, time: t - 1, score: pexp(p_change) });
                next.push(Beam { j: j - 1, t: t - 1, score: change, path: p });
            }
        }
        // Python sorted(key, reverse=True) is stable: equal scores keep their order. A NaN key
        // compares false both ways, which a stable merge treats as "not less": keep order.
        let mut idx: Vec<usize> = (0..next.len()).collect();
        idx.sort_by(|&a, &b| {
            let (x, y) = (next[a].score, next[b].score);
            if y > x { std::cmp::Ordering::Greater } else if x > y { std::cmp::Ordering::Less } else { std::cmp::Ordering::Equal }
        });
        idx.truncate(width);
        let mut slots: Vec<Option<Beam>> = next.into_iter().map(Some).collect();
        beams = idx.into_iter().map(|i| slots[i].take().unwrap()).collect();
        if beams.is_empty() { break; }
    }
    let mut best = beams.into_iter().next()?;
    let j = best.j;
    let mut t = best.t;
    while t > 0 { best.path.push(Point { token: j, time: t - 1, score: pexp(e.at(t - 1, blank)) }); t -= 1; }
    best.path.reverse();
    Some(best.path)
}

/// A char's frames [start, end) as whisperx's `merge_repeats` would give them, after the lab's
/// trimmed char tails (spirivia-lab `liblab/asr.py` `trimmed_char_tails`); NaN for an untimed char.
struct CharSeg { start: f64, end: f64, score: f64 }

/// `merge_repeats` with the lab's rule on top (whisperx's trellis has no state after a token, so a
/// stay scores the blank and every blank frame after a char joins its span):
/// - a span ends after the last of its frames where the token's own emission beats the blank (the
///   wildcard's best non-blank for `*`), compared in f32; at least its first frame stays; the score is
///   the mean (sequential f64 sum) over the frames kept. Starts are unchanged.
/// - within a word ("|"-separated) only the dictionary chars heard (own emission beats the blank on the
///   frame that enters the char, or in its span) carry times; the rest are NaN, skipped by the word and
///   sentence min/max. A word with no heard char keeps all its dictionary chars; one with no
///   dictionary char (a number) keeps its wildcards. The trellis places unheard chars and wildcards
///   wherever the blanks cost least, so they would pull word edges into gaps.
fn merge_repeats(path: &[Point], e: &Emission, tokens: &[i64], clean: &[char], blank: usize) -> Vec<CharSeg> {
    let emitted = |t: usize, tok: i64| wildcard(e, t, tok, blank) > e.at(t, blank);
    let (mut i1, mut i2) = (0, 0);
    let (mut out, mut heard) = (Vec::new(), Vec::new());
    while i1 < path.len() {
        while i2 < path.len() && path[i1].token == path[i2].token { i2 += 1; }
        let tok = tokens[path[i1].token];
        let mut k = i2;
        while k > i1 + 1 && !emitted(path[k - 1].time, tok) { k -= 1; }
        let t0 = path[i1].time;
        heard.push(emitted(path[k - 1].time, tok) || (t0 > 0 && emitted(t0 - 1, tok)));
        let mut s = 0f64;
        for p in &path[i1..k] { s += p.score; }
        out.push(CharSeg { start: t0 as f64, end: (path[k - 1].time + 1) as f64, score: s / (k - i1) as f64 });
        i1 = i2;
    }
    if out.len() != tokens.len() { return out; } // align() reports it
    let mut w0 = 0;
    for i in 0..=tokens.len() {
        if i == tokens.len() || clean[i] == '|' {
            let dict: Vec<usize> = (w0..i).filter(|&k| tokens[k] != -1).collect();
            let heard_dict: Vec<usize> = dict.iter().copied().filter(|&k| heard[k]).collect();
            let timed = if !heard_dict.is_empty() { heard_dict } else if !dict.is_empty() { dict } else { (w0..i).collect() };
            for k in w0..i { if !timed.contains(&k) { out[k].start = f64::NAN; out[k].end = f64::NAN; } }
            w0 = i + 1;
        }
    }
    out
}

/// Python's `round(x, 3)` on a float: correctly rounded, ties to even on the exact binary value.
pub fn py_round3(x: f64) -> f64 {
    if !x.is_finite() { return x; }
    format!("{x:.3}").parse().unwrap()
}

/// numpy's `round(x, 3)`: rint(x * 1000) / 1000.
pub fn np_round3(x: f64) -> f64 { (x * 1000.0).round_ties_even() / 1000.0 }

/// numpy's pairwise sum (add.reduce over a contiguous float64 array).
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = -0.0f64;
        for x in a { r += x; }
        return r;
    }
    if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 { for j in 0..8 { r[j] += a[i + j]; } i += 8; }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n { res += a[i]; i += 1; }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

fn nanmin(v: impl Iterator<Item = Option<f64>>) -> Option<f64> { v.flatten().filter(|x| !x.is_nan()).fold(None, |m, x| Some(m.map_or(x, |m: f64| if x < m { x } else { m }))) }
fn nanmax(v: impl Iterator<Item = Option<f64>>) -> Option<f64> { v.flatten().filter(|x| !x.is_nan()).fold(None, |m, x| Some(m.map_or(x, |m: f64| if x > m { x } else { m }))) }
/// pandas Series.mean (skipna, no bottleneck): NaN filled with 0, numpy sum, divided by the count.
fn pd_mean(v: &[Option<f64>]) -> Option<f64> {
    let filled: Vec<f64> = v.iter().map(|x| x.filter(|y| !y.is_nan()).unwrap_or(0.0)).collect();
    let count = v.iter().filter(|x| x.is_some_and(|y| !y.is_nan())).count();
    if count == 0 { return None; }
    Some(np_sum(&filled) / count as f64)
}

/// pandas `interpolate(method="nearest")` (scipy interp1d over the integer index, half-integers round
/// down), then ffill, then bfill; with at most one valid value only ffill + bfill.
fn interpolate_nearest(x: &[Option<f64>]) -> Vec<Option<f64>> {
    let valid: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_some()).collect();
    let mut y = x.to_vec();
    if valid.len() > 1 {
        let (lo, hi) = (valid[0], *valid.last().unwrap());
        for i in lo..=hi {
            if y[i].is_some() { continue; }
            let k = valid.partition_point(|&v| v < i); // valid[k-1] < i < valid[k]
            let (a, b) = (valid[k - 1], valid[k]);
            // nearest; at the exact midpoint, the lower neighbour
            y[i] = if 2 * i <= a + b { x[a] } else { x[b] };
        }
    }
    let mut last = None;
    for v in y.iter_mut() { if v.is_some() { last = *v; } else { *v = last; } }
    let mut next = None;
    for v in y.iter_mut().rev() { if v.is_some() { next = *v; } else { *v = next; } }
    y
}

/// Finish the alignment from the emissions of every `Prep::Run` segment (`ems[i]` for segment i).
pub fn align(segs: &[SegIn], spans: &[Vec<(usize, usize)>], d: &Dict, preps: &[Prep], ems: &[Option<Emission>]) -> Result<Aligned, AlignError> {
    let blank = blank_id(d) as usize;
    let mut out: Vec<SegOut> = Vec::new();
    for (sdx, s) in segs.iter().enumerate() {
        let keep = SegOut { text: s.text.clone(), start: s.start, end: s.end, words: vec![] };
        let Prep::Run { tokens, clean, clean_cdx, .. } = &preps[sdx] else { out.push(keep); continue };
        let e = ems.get(sdx).and_then(|x| x.as_ref()).ok_or(AlignError::Emissions(sdx))?;
        if e.data.len() != e.frames * e.vocab || e.frames == 0 || blank >= e.vocab { return Err(AlignError::Emissions(sdx)); }
        let tr = trellis(e, tokens, blank);
        let Some(path) = backtrack_beam(&tr, e, tokens, blank, 2) else { out.push(keep); continue };
        let cs = merge_repeats(&path, e, tokens, clean, blank);
        if cs.len() != clean.len() { return Err(AlignError::Raises(sdx, "path does not cover every token")); }
        if e.frames < 2 { return Err(AlignError::Raises(sdx, "division by zero: one emission frame")); }
        let (t1, t2) = (s.start, s.end);
        let ratio = (t2 - t1) * 1.0 / (e.frames - 1) as f64;
        let text: Vec<char> = s.text.chars().collect();
        struct Ch { c: char, start: Option<f64>, end: Option<f64>, score: Option<f64>, widx: usize }
        let mut chars = Vec::with_capacity(text.len());
        let mut widx = 0;
        let mut pos = clean_cdx.iter();
        let mut k = 0usize;
        let mut nextc = pos.next();
        for (cdx, ch) in text.iter().enumerate() {
            let (mut st, mut en, mut sc) = (None, None, None);
            if nextc == Some(&cdx) {
                let c = &cs[k];
                st = Some(py_round3(c.start * ratio + t1));
                en = Some(py_round3(c.end * ratio + t1));
                sc = Some(py_round3(c.score));
                k += 1;
                nextc = pos.next();
            }
            chars.push(Ch { c: *ch, start: st, end: en, score: sc, widx });
            if cdx == text.len() - 1 || text[cdx + 1] == ' ' { widx += 1; }
        }
        // sentences
        struct Sent { text: String, start: Option<f64>, end: Option<f64>, words: Vec<Word> }
        let mut sents: Vec<Sent> = Vec::new();
        for &(ss, se) in &spans[sdx] {
            let cur: Vec<&Ch> = chars.iter().enumerate().filter(|(i, _)| *i >= ss && *i <= se).map(|(_, c)| c).collect();
            let stext: String = text[ss.min(text.len())..se.min(text.len())].iter().collect();
            let sstart = nanmin(cur.iter().map(|c| c.start));
            let send = nanmax(cur.iter().filter(|c| c.c != ' ').map(|c| c.end));
            let mut order: Vec<usize> = Vec::new();
            for c in &cur { if !order.contains(&c.widx) { order.push(c.widx); } }
            let mut words = Vec::new();
            for w in order {
                let wc: Vec<&&Ch> = cur.iter().filter(|c| c.widx == w).collect();
                let wt: Vec<char> = wc.iter().map(|c| c.c).collect();
                let word = py_strip(&wt);
                if word.is_empty() { continue; }
                let wc: Vec<&&Ch> = wc.into_iter().filter(|c| c.c != ' ').collect();
                let scores: Vec<Option<f64>> = wc.iter().map(|c| c.score).collect();
                words.push(Word {
                    word,
                    start: nanmin(wc.iter().map(|c| c.start)),
                    end: nanmax(wc.iter().map(|c| c.end)),
                    score: pd_mean(&scores).map(np_round3),
                });
            }
            sents.push(Sent { text: stext, start: sstart, end: send, words });
        }
        let st = interpolate_nearest(&sents.iter().map(|s| s.start).collect::<Vec<_>>());
        let en = interpolate_nearest(&sents.iter().map(|s| s.end).collect::<Vec<_>>());
        // groupby(["start", "end"]): sorted keys, NaN keys dropped, rows in order within a group
        let mut groups: Vec<((f64, f64), Vec<usize>)> = Vec::new();
        for i in 0..sents.len() {
            let (Some(a), Some(b)) = (st[i], en[i]) else { continue };
            match groups.iter_mut().find(|g| g.0 .0 == a && g.0 .1 == b) { Some(g) => g.1.push(i), None => groups.push(((a, b), vec![i])) }
        }
        groups.sort_by(|x, y| x.0 .0.partial_cmp(&y.0 .0).unwrap().then(x.0 .1.partial_cmp(&y.0 .1).unwrap()));
        for ((a, b), rows) in groups {
            let text = rows.iter().map(|&i| sents[i].text.as_str()).collect::<Vec<_>>().join(" ");
            let words = rows.iter().flat_map(|&i| sents[i].words.clone()).collect();
            out.push(SegOut { text, start: a, end: b, words });
        }
    }
    let word_segments = out.iter().flat_map(|s| s.words.clone()).collect();
    Ok(Aligned { segments: out, word_segments })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_and_numpy_rounding() {
        assert_eq!(py_round3(0.0625), 0.062);
        assert_eq!(py_round3(0.1875), 0.188);
        assert_eq!(py_round3(2.675), 2.675);
        assert_eq!(np_round3(0.0625), 0.062);
    }
    /// "ab abb." over 50 frames: the second word is heard as "ab" at frames 20-24 (its last "b" is
    /// never emitted), then a laugh (blank) up to the segment end, whose last frame is the next
    /// speaker's first sound (the "." wildcard lands there). The second word ends after its last
    /// heard char, not at the segment end.
    #[test]
    fn char_tails_end_at_their_last_emitted_frame() {
        let d: Dict = [("<pad>", 0), ("a", 1), ("b", 2), ("|", 3)].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let (nf, nv) = (50, 4);
        let mut data = vec![-20f32; nf * nv];
        let mut put = |t: usize, v: usize| { for u in 0..nv { data[t * nv + u] = if u == v { -0.01 } else { -20.0 }; } };
        for t in 0..nf { put(t, 0); }
        for (t, v) in [(5, 1), (6, 1), (8, 2), (12, 3), (20, 1), (23, 2), (49, 1)] { put(t, v); }
        let e = Emission { frames: nf, vocab: nv, data };
        let segs = vec![SegIn { start: 0.0, end: 0.98, text: "ab abb.".into() }];
        let preps = prepare(&segs, &d, 16000);
        let got = align(&segs, &[vec![(0, 7)]], &d, &preps, &[Some(e)]).unwrap();
        let w = &got.word_segments;
        assert_eq!(w.len(), 2);
        // the trellis consumes a token's emission on the transition into it, so a char's span starts
        // one frame after the frame that emits it (whisperx's labelling, unchanged); the first "b" is
        // emitted at 23, its span starts at 24 and keeps 24; the second "b" lands wherever the trellis
        // puts it and is untimed; the blanks up to 48 are a gap
        assert_eq!(w[1].end, Some(0.5), "{w:?}");
        assert!(w[0].end.unwrap() < w[1].start.unwrap());
    }
    #[test]
    fn nearest_interpolation_rounds_half_down() {
        let v = interpolate_nearest(&[None, Some(1.0), None, Some(3.0), None, None, Some(7.0), None]);
        assert_eq!(v, vec![Some(1.0), Some(1.0), Some(1.0), Some(3.0), Some(3.0), Some(7.0), Some(7.0), Some(7.0)]);
    }
}
