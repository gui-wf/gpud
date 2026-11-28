//! T3 (align host half): whisperx's trellis, beam backtrack and word merge on the host, fed the
//! reference torch emissions, must reproduce whisperx's output bit for bit on every canary file.
mod common;
use common::w2v::*;
use spirivia_infer::models::align;

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn trellis_and_merge_bit_equal_to_whisperx() {
    assert!(!align_tags("").is_empty(), "no align fixtures");
    let mut total = 0;
    for suf in ["", ".t4"] {
        for tag in align_tags(suf) {
            let f = load_align(&tag);
            let preps = align::prepare(&f.segs, &f.dict, f.audio.len());
            let ems = ems_by_segment(&preps, &f.ems);
            for (p, e) in preps.iter().zip(&ems) {
                if let (align::Prep::Run { f1, f2, .. }, Some(e)) = (p, e) {
                    let w = align::wave(&f.audio, *f1, *f2);
                    assert_eq!(spirivia_infer::models::wav2vec2::frames(w.len() as u32) as usize, e.frames, "{tag}: frame count");
                }
            }
            let got = align::align(&f.segs, &f.spans, &f.dict, &preps, &ems).expect("align");
            let d = diff_words(&got.word_segments, &f.expect.word_segments);
            eprintln!("{tag}: {} words, text {} time {} score {} presence {}", d.words, d.text_diff, d.time_diff, d.score_diff, d.presence_diff);
            assert_eq!(got.segments.len(), f.expect.segments.len(), "{tag}: segment count");
            for (a, b) in got.segments.iter().zip(&f.expect.segments) {
                assert_eq!(a.text, b.text, "{tag}");
                assert_eq!(a.start.to_bits(), b.start.to_bits(), "{tag}");
                assert_eq!(a.end.to_bits(), b.end.to_bits(), "{tag}");
            }
            assert_eq!(d.text_diff + d.time_diff + d.score_diff + d.presence_diff, 0, "{tag}: words differ");
            total += d.words;
        }
    }
    eprintln!("bit-equal on {total} words");
}

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn dictionary_from_vocab_matches_whisperx() {
    let f = load_align(&align_tags("")[0]);
    let vocab = checkpoint().parent().unwrap().parent().unwrap().join("634ac655299bcdc46c83bc01da9bab52d2987e4f/vocab.json");
    let d = align::dict_from_vocab(&std::fs::read_to_string(vocab).unwrap()).unwrap();
    assert_eq!(d, f.dict);
}

#[test]
#[ignore = "needs SPIRIVIA_INFER_FIXTURES"]
fn mutation_one_emission_changes_the_words() {
    let tag = align_tags("").into_iter().max_by_key(|t| load_align(t).ems.len()).unwrap();
    let f = load_align(&tag);
    let preps = align::prepare(&f.segs, &f.dict, f.audio.len());
    let mut ems = ems_by_segment(&preps, &f.ems);
    let e = ems.iter_mut().flatten().max_by_key(|e| e.frames).unwrap();
    for t in e.frames / 3..2 * e.frames / 3 { e.data[t * e.vocab] += 50.0; }
    let got = align::align(&f.segs, &f.spans, &f.dict, &preps, &ems).expect("align");
    let d = diff_words(&got.word_segments, &f.expect.word_segments);
    assert!(d.time_diff > 0, "the comparison must see a perturbed emission");
}
