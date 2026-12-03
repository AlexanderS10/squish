//! Sidecar wire bytes, pricing, binding, corruption and stamps.

use super::*;
use crate::lsx::{CountingSink, FileSink, ListCursor, LsxWriter, verify};
use crate::rinv;
use common::tmp::TempDir;
use std::fs;
use std::path::PathBuf;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn write_base(
    path: &Path,
    layout: Layout,
    row: Vec<f32>,
    lists: &[(Vec<u32>, Vec<u8>)],
) -> LsxIndex {
    let mut w = LsxWriter::new(
        FileSink::create(path).unwrap(),
        layout,
        vec![row],
        vec![],
        0,
    )
    .unwrap();
    for (d, c) in lists {
        w.write_term(d, c).unwrap();
    }
    w.finish().unwrap();
    verify(path).unwrap()
}

#[test]
fn toy_sidecar_matches_hand_computed_wire_bytes() {
    let dir = TempDir::new("hi-wire");
    let layout = Layout {
        num_docs: 1000,
        num_terms: 2,
        block: 4,
        bits: 2,
        packing: Packing::Fixed,
        per_term_scope: false,
    };
    let base = write_base(
        &dir.path().join("b.lsx"),
        layout,
        vec![1.0, 2.0, 3.0, 4.0],
        &[
            (vec![1], vec![0]),
            (vec![3, 10, 77, 300, 500, 900], vec![0, 2, 0, 1, 3, 1]),
        ],
    );
    let params = HiParams {
        mode: ClipMode::A,
        b_high: 2,
        block: 4,
        packing: Packing::Fixed,
        p: 2,
        l_min: 4,
        num_docs: 1000,
        num_terms: 2,
        base: base.identity(),
    };
    let path = dir.path().join("b.hi");
    let mut w = HiWriter::new(FileSink::create(&path).unwrap(), params, &[1]).unwrap();
    w.write_term(&[10, 500], &[2, 3], 4.0, 2.0).unwrap();
    let (_, bytes) = w.finish().unwrap();

    let mut want = b"LSRHIX01".to_vec();
    want.extend_from_slice(&[1, 0, 0, 2, 4, 0, 0, 0]); // version, mode A, b_high, block, fx, reserved
    want.extend_from_slice(&[2, 0, 0, 0, 4, 0, 0, 0]); // p, L_min
    want.extend_from_slice(&[2, 0, 0, 0, 1, 0, 0, 0]); // V, C
    want.extend_from_slice(&72u64.to_le_bytes());
    want.extend_from_slice(&96u64.to_le_bytes());
    want.extend_from_slice(&base.identity().len.to_le_bytes());
    want.extend_from_slice(&base.identity().header_lexicon_hash.to_le_bytes());
    want.extend_from_slice(&[0b10, 0, 0, 0, 0]); // term map bitmap + one rank sample
    want.extend_from_slice(&[0, 0, 0]); // pad to 72
    want.extend_from_slice(&[0; 8]); // list offset
    want.extend_from_slice(&[2, 0, 0, 0]); // df
    want.extend_from_slice(&[0, 0, 0x80, 0x40, 0, 0, 0, 0x40]); // max 4.0, cap 2.0
    want.extend_from_slice(&[0; 4]); // pad to 96
    want.extend_from_slice(&[0xf4, 1, 0, 0, 0, 0, 0, 0, 9]); // last 500, offset 0, w_d 9
    want.extend_from_slice(&[0x0a, 0xd2, 0x03]); // gaps 10, 489 at 9 bits = 0x3d20a
    want.push(0x0e); // codes 2, 3 at 2 bits
    let got = fs::read(&path).unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(a, b, "byte {i}");
    }
    assert_eq!(bytes.file_len(), want.len() as u64);
    assert_eq!(bytes.header, 64 + 3 + 4);
    assert_eq!((bytes.cb_map, bytes.lexicon), (5, 20));
    // The oracle agrees, and so does the counting writer.
    let mut pricer = HiPricer::new(4, Packing::Fixed, 2);
    pricer.add_list(&[10, 500], &[2, 3]);
    assert_eq!(pricer.finish(2, 1), bytes);
    let mut cw = HiWriter::new(CountingSink::default(), params, &[1]).unwrap();
    cw.write_term(&[10, 500], &[2, 3], 4.0, 2.0).unwrap();
    let (sink, cbytes) = cw.finish().unwrap();
    assert_eq!((cbytes, sink.file_len()), (bytes, want.len() as u64));

    let hi = hi_verify(&path, &base, &|_, _| Ok(())).unwrap();
    assert!(hi_is_verified(&path, &base).unwrap());
    assert_eq!(hi.component_bytes(), bytes);
    assert_eq!(
        (hi.mode(), hi.b_high(), hi.num_clipped()),
        (ClipMode::A, 2, 1)
    );
    assert!(hi.list(0).is_none() && hi.list(1).is_some() && hi.list(2).is_none());
    let h = hi.list(1).unwrap();
    assert_eq!((h.df, h.max_value, h.cap_value), (2, 4.0, 2.0));
    let mut c = ListCursor::<false>::new(h.list);
    assert_eq!(c.next(), 10);
    assert_eq!(c.code(), Some(2));
    assert_eq!(c.next(), 500);
    assert_eq!(c.code(), Some(3));
    assert_eq!(c.next(), u32::MAX);
    HiIndex::open_verified(&path, &base).unwrap();
}

/// A base with long lists and a consistent setting A sidecar over `bits`-bit codes.
struct Fixture {
    dir: TempDir,
    base: LsxIndex,
    base_path: PathBuf,
    hi_path: PathBuf,
    params: HiParams,
    lists: Vec<HighList>,
}

/// `(term, docids, codes, max_value, cap_value)` of one clipped term.
type HighList = (u32, Vec<u32>, Vec<u8>, f32, f32);

const FIXTURE_TERMS: u32 = 600;

fn fixture(seed: u64, block: u16, packing: Packing) -> Fixture {
    let mut rng = Rng(seed | 1);
    let (bits, num_docs) = (3u8, 6000u32);
    let row: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let mut base_lists = Vec::new();
    let mut lists = Vec::new();
    for t in 0..FIXTURE_TERMS {
        let clipped = t % 7 == 3 || (511..=513).contains(&t);
        let df = if clipped {
            300 + rng.below(1200)
        } else {
            rng.below(120)
        } as usize;
        let mut docs: Vec<u32> = (0..num_docs)
            .filter(|_| rng.below(num_docs as u64) < df as u64)
            .collect();
        docs.truncate(df);
        let cc = 2 + rng.below(4) as u8;
        let mut codes: Vec<u8> = docs
            .iter()
            .map(|_| rng.below(cc as u64 + 1) as u8)
            .collect();
        if clipped && docs.len() > 256 {
            let m = docs.len() / 64;
            let k = 1 + rng.below(m as u64) as usize;
            let mut at: Vec<usize> = (0..docs.len()).collect();
            for i in 0..k {
                let j = i + rng.below((at.len() - i) as u64) as usize;
                at.swap(i, j);
            }
            let mut high: Vec<usize> = at[..k].to_vec();
            high.sort_unstable();
            let hd: Vec<u32> = high.iter().map(|&i| docs[i]).collect();
            let mut hc = Vec::new();
            for &i in &high {
                codes[i] = cc + 1 + rng.below(7 - cc as u64) as u8;
                hc.push(codes[i]);
            }
            let max = *hc.iter().max().unwrap();
            lists.push((t, hd, hc, f32::from(max) + 1.0, f32::from(cc) + 1.0));
        }
        base_lists.push((docs, codes));
    }
    let dir = TempDir::new("hi-fixture");
    let base_path = dir.path().join("base.lsx");
    let layout = Layout {
        num_docs,
        num_terms: FIXTURE_TERMS,
        block,
        bits,
        packing,
        per_term_scope: false,
    };
    let base = write_base(&base_path, layout, row, &base_lists);
    let params = HiParams {
        mode: ClipMode::A,
        b_high: bits,
        block,
        packing,
        p: 64,
        l_min: 256,
        num_docs,
        num_terms: FIXTURE_TERMS,
        base: base.identity(),
    };
    let hi_path = dir.path().join("base.hi");
    let terms: Vec<u32> = lists.iter().map(|l| l.0).collect();
    let mut w = HiWriter::new(FileSink::create(&hi_path).unwrap(), params, &terms).unwrap();
    for (_, d, c, max, cap) in &lists {
        w.write_term(d, c, *max, *cap).unwrap();
    }
    w.finish().unwrap();
    Fixture {
        dir,
        base,
        base_path,
        hi_path,
        params,
        lists,
    }
}

#[test]
fn counting_writer_file_and_oracle_agree_and_lists_round_trip() {
    for (block, packing) in [
        (64u16, Packing::Fixed),
        (128, Packing::Adaptive),
        (256, Packing::Fixed),
        (64, Packing::Adaptive),
    ] {
        let f = fixture(9 + block as u64, block, packing);
        assert!(f.lists.len() > 40, "{}", f.lists.len());
        let terms: Vec<u32> = f.lists.iter().map(|l| l.0).collect();
        let mut cw = HiWriter::new(CountingSink::default(), f.params, &terms).unwrap();
        let mut pricer = HiPricer::new(block, packing, f.params.b_high);
        for (_, d, c, max, cap) in &f.lists {
            cw.write_term(d, c, *max, *cap).unwrap();
            pricer.add_list(d, c);
        }
        let (sink, counted) = cw.finish().unwrap();
        let priced = pricer.finish(FIXTURE_TERMS, terms.len() as u32);
        let file_len = fs::metadata(&f.hi_path).unwrap().len();
        assert_eq!(counted, priced, "block {block} {packing:?}");
        assert_eq!(sink.file_len(), file_len);
        assert_eq!(counted.file_len(), file_len);
        let hi = HiIndex::open(&f.hi_path, &f.base).unwrap();
        assert_eq!(hi.component_bytes(), priced);
        assert_eq!(hi.terms().collect::<Vec<_>>(), terms);
        // Terms across the 512 rank-sample boundary resolve to the right lists.
        for (t, d, c, max, cap) in &f.lists {
            let h = hi.list(*t).unwrap();
            assert_eq!(
                (h.df as usize, h.max_value, h.cap_value),
                (d.len(), *max, *cap)
            );
            let mut cur = ListCursor::<false>::new(h.list);
            let (mut docs, mut codes, mut buf) = (vec![], vec![], vec![]);
            while cur.advance_block() != u32::MAX {
                docs.extend_from_slice(cur.block_docids());
                cur.decode_codes(&mut buf);
                codes.extend(buf.iter().map(|&x| x as u8));
            }
            assert_eq!((&docs, &codes), (d, c));
        }
        assert!((0..FIXTURE_TERMS).filter(|&t| hi.list(t).is_some()).count() == terms.len());
        assert!(hi.list(FIXTURE_TERMS).is_none());
    }
}

#[test]
fn writer_rejects_bad_input() {
    let f = fixture(77, 128, Packing::Fixed);
    let terms = [3u32, 10];
    let mk = || HiWriter::new(CountingSink::default(), f.params, &terms).unwrap();
    let ok = (&[5u32, 9][..], &[4u8, 5][..]);
    // empty list, non-finite / non-positive bounds, cap >= max in setting A
    assert!(mk().write_term(&[], &[], 2.0, 1.0).is_err());
    for (max, cap) in [
        (f32::NAN, 1.0),
        (0.0, 1.0),
        (4.0, 0.0),
        (4.0, 4.0),
        (3.0, 4.0),
    ] {
        assert!(
            mk().write_term(ok.0, ok.1, max, cap).is_err(),
            "{max} {cap}"
        );
    }
    // docids unsorted / out of range / code out of range (>= 2^b_high)
    assert!(mk().write_term(&[9, 5], &[4, 5], 4.0, 2.0).is_err());
    assert!(mk().write_term(&[5, 6000], &[4, 5], 4.0, 2.0).is_err());
    assert!(mk().write_term(&[5, 6], &[4, 8], 4.0, 2.0).is_err());
    // missing and surplus lists; unsorted / out-of-range clipped terms
    assert!(mk().finish().is_err());
    let mut w = mk();
    w.write_term(ok.0, ok.1, 4.0, 2.0).unwrap();
    w.write_term(ok.0, ok.1, 4.0, 2.0).unwrap();
    assert!(w.write_term(ok.0, ok.1, 4.0, 2.0).is_err());
    assert!(HiWriter::new(CountingSink::default(), f.params, &[10, 3]).is_err());
    assert!(HiWriter::new(CountingSink::default(), f.params, &[FIXTURE_TERMS]).is_err());
}

fn mutated(f: &Fixture, name: &str, edit: impl FnOnce(&mut Vec<u8>)) -> PathBuf {
    let mut bytes = fs::read(&f.hi_path).unwrap();
    edit(&mut bytes);
    let p = f.dir.path().join(name);
    fs::write(&p, bytes).unwrap();
    p
}

#[test]
fn every_structural_corruption_is_rejected_and_none_panic() {
    let f = fixture(5, 128, Packing::Fixed);
    let hi = HiIndex::open(&f.hi_path, &f.base).unwrap();
    let (lex, post) = (hi.sections.lexicon, hi.sections.postings);
    let (map_end, lex_end) = (hi.sections.map_end, hi.sections.lexicon_end);
    let postings_len = fs::metadata(&f.hi_path).unwrap().len() as usize - post;
    drop(hi);
    // (name, edit)
    type Edit = Box<dyn Fn(&mut Vec<u8>)>;
    let cases: Vec<(&str, Edit)> = vec![
        ("magic", Box::new(|b| b[0] ^= 1)),
        ("version", Box::new(|b| b[8] = 2)),
        ("mode", Box::new(|b| b[10] = 2)),
        ("b_high zero", Box::new(|b| b[11] = 0)),
        ("b_high nine", Box::new(|b| b[11] = 9)),
        ("b_high != base", Box::new(|b| b[11] = 4)),
        ("block", Box::new(|b| b[12] = 64)),
        ("packing", Box::new(|b| b[14] = 1)),
        ("packing value", Box::new(|b| b[14] = 7)),
        ("reserved", Box::new(|b| b[15] = 1)),
        ("V", Box::new(|b| b[24] ^= 1)),
        ("C", Box::new(|b| b[28] ^= 1)),
        ("off_lexicon", Box::new(|b| b[32] ^= 8)),
        ("off_postings", Box::new(|b| b[40] ^= 8)),
        ("base length", Box::new(|b| b[48] ^= 1)),
        ("base hash", Box::new(|b| b[56] ^= 1)),
        ("rank sample", Box::new(move |b| b[map_end - 1] ^= 1)),
        ("bitmap tail", Box::new(move |b| b[64 + 74] |= 0x80)),
        ("map padding", Box::new(move |b| b[lex - 1] = 1)),
        (
            "lexicon padding",
            Box::new(move |b| {
                if post > lex_end {
                    b[post - 1] = 1
                } else {
                    b[0] ^= 1
                }
            }),
        ),
        ("lexicon df", Box::new(move |b| b[lex + 8] ^= 1)),
        ("lexicon max", Box::new(move |b| b[lex + 12] ^= 1)),
        ("lexicon cap", Box::new(move |b| b[lex + 16] ^= 1)),
        (
            "lexicon cap is not below max",
            Box::new(move |b| {
                let max: [u8; 4] = b[lex + 12..lex + 16].try_into().unwrap();
                b[lex + 16..lex + 20].copy_from_slice(&max)
            }),
        ),
        ("first list offset", Box::new(move |b| b[lex] = 8)),
        ("second list offset", Box::new(move |b| b[lex + 20] ^= 1)),
        ("directory last_docid", Box::new(move |b| b[post] ^= 1)),
        (
            "directory payload_offset",
            Box::new(move |b| b[post + 4] = 7),
        ),
        ("directory width", Box::new(move |b| b[post + 8] ^= 0x20)),
        (
            "truncated",
            Box::new(move |b| b.truncate(post + postings_len - 1)),
        ),
        ("truncated to header", Box::new(|b| b.truncate(70))),
        ("trailing byte", Box::new(|b| b.push(0))),
    ];
    for (name, edit) in &cases {
        let p = mutated(&f, "m.hi", |b| edit(b));
        assert!(
            HiIndex::open(&p, &f.base).is_err(),
            "corruption {name:?} was accepted"
        );
        assert!(HiIndex::open_verified(&p, &f.base).is_err(), "{name:?}");
    }
    // A payload bit flip changes a decoded docid or code, which the full decode must catch
    // in at least the cases that violate an invariant; it must never panic in any case.
    let mut rng = Rng(0xFEED);
    let len = fs::metadata(&f.hi_path).unwrap().len() as usize;
    let mut rejected = 0;
    for i in 0..1500 {
        let at = if i % 2 == 0 {
            rng.below(len as u64) as usize
        } else {
            64 + rng.below(300) as usize
        };
        let bit = 1u8 << rng.below(8);
        let p = mutated(&f, "fuzz.hi", |b| b[at] ^= bit);
        if let Ok(h) = HiIndex::open(&p, &f.base) {
            // Whatever opens must be fully readable.
            for t in h.terms().collect::<Vec<_>>() {
                let l = h.list(t).unwrap();
                let mut c = ListCursor::<false>::new(l.list);
                while c.advance_block() != u32::MAX {
                    let _ = c.block_docids();
                }
            }
        } else {
            rejected += 1;
        }
    }
    assert!(rejected > 500, "only {rejected} of 1500 mutations rejected");
}

#[test]
fn sidecar_bound_to_another_base_is_rejected() {
    let f = fixture(21, 128, Packing::Fixed);
    // A base with the identical geometry but one extra posting: another identity.
    let g = fixture(22, 128, Packing::Fixed);
    let err = HiIndex::open(&f.hi_path, &g.base)
        .err()
        .expect("different base")
        .to_string();
    assert!(err.contains("different base"), "{err}");
    // Re-encoding the base in place (same length, different bytes) changes the hash.
    let mut bytes = fs::read(&f.base_path).unwrap();
    bytes[70] ^= 1; // inside the lexicon
    let other = f.dir.path().join("other.lsx");
    fs::write(&other, bytes).unwrap();
    assert!(
        LsxIndex::open(&other).is_err() || {
            let o = LsxIndex::open(&other).unwrap();
            HiIndex::open(&f.hi_path, &o).is_err()
        }
    );
    // Geometry: a base with another block size is rejected before any decode.
    let h = fixture(23, 64, Packing::Fixed);
    assert!(HiIndex::open(&f.hi_path, &h.base).is_err());
    HiIndex::open(&f.hi_path, &f.base).unwrap();
}

#[test]
fn stamps_require_a_full_decode_and_go_stale() {
    let f = fixture(31, 128, Packing::Adaptive);
    assert!(!hi_is_verified(&f.hi_path, &f.base).unwrap());
    assert!(HiIndex::open_verified(&f.hi_path, &f.base).is_err());
    let _ = hi_verify(&f.hi_path, &f.base, &|_, _| Ok(())).unwrap();
    assert!(hi_is_verified(&f.hi_path, &f.base).unwrap());
    HiIndex::open_verified(&f.hi_path, &f.base).unwrap();
    // A `finish` rejection leaves no stamp.
    let g = fixture(32, 128, Packing::Fixed);
    let err = hi_verify_with(
        &g.hi_path,
        &g.base,
        Some(&|_, _| Ok(())),
        |_| Ok((|_: DecodedBlock<'_>| Ok(()), ())),
        |_, ()| -> Result<()> { anyhow::bail!("rejected by the caller") },
    )
    .err()
    .expect("rejected")
    .to_string();
    assert!(err.contains("rejected by the caller"));
    assert!(!hi_is_verified(&g.hi_path, &g.base).unwrap());
    // Modifying the file in place (same bytes, new mtime) makes the stamp stale.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let bytes = fs::read(&f.hi_path).unwrap();
    let rewritten = f.dir.path().join("rewritten.hi");
    fs::write(&rewritten, &bytes).unwrap();
    fs::copy(
        rinv::sidecar(&f.hi_path, ".verified.json"),
        rinv::sidecar(&rewritten, ".verified.json"),
    )
    .unwrap();
    assert!(
        !hi_is_verified(&rewritten, &f.base).unwrap(),
        "a copied stamp must not match"
    );
}

/// A setting B pair: a 1-bit base (points 1.0 and 10.0) whose term 0 has 257 postings at docids
/// `3 i`, all at code 0 except `i = 10` and `i = 20` (the two top-code postings, docids 30 and
/// 60), plus two one-posting lists. Its clip rule (`p = 64`) allows `floor(257 / 64) = 4` high
/// postings.
struct BFixture {
    dir: TempDir,
    base: LsxIndex,
}

fn b_fixture() -> BFixture {
    let dir = TempDir::new("hi-b");
    let layout = Layout {
        num_docs: 1000,
        num_terms: 3,
        block: 64,
        bits: 1,
        packing: Packing::Fixed,
        per_term_scope: false,
    };
    let docs: Vec<u32> = (0..257).map(|i| 3 * i).collect();
    let codes: Vec<u8> = (0..257).map(|i| u8::from(i == 10 || i == 20)).collect();
    let base = write_base(
        &dir.path().join("low.lsx"),
        layout,
        vec![1.0, 10.0],
        &[(docs, codes), (vec![1], vec![0]), (vec![2], vec![0])],
    );
    BFixture { dir, base }
}

impl BFixture {
    fn params(&self) -> HiParams {
        HiParams {
            mode: ClipMode::B,
            b_high: 2,
            block: 64,
            packing: Packing::Fixed,
            p: 64,
            l_min: 256,
            num_docs: 1000,
            num_terms: 3,
            base: self.base.identity(),
        }
    }

    /// Writes a one-list sidecar for term 0.
    fn write(&self, name: &str, docs: &[u32], codes: &[u8], max_value: f32) -> Result<PathBuf> {
        let path = self.dir.path().join(name);
        let mut w = HiWriter::new(FileSink::create(&path)?, self.params(), &[0])?;
        w.write_term(docs, codes, max_value, 1.0)?;
        w.finish()?;
        Ok(path)
    }

    fn verify(&self, path: &Path) -> Result<HiIndex> {
        hi_verify(path, &self.base, &|_, _| Ok(()))
    }
}

#[test]
fn setting_b_codes_must_end_at_the_top_code() {
    let f = b_fixture();
    let ok = f.write("ok.hi", &[30, 60], &[1, 3], 0.75).unwrap();
    f.verify(&ok).unwrap();
    HiIndex::open_verified(&ok, &f.base).unwrap();
    let bad = f.write("bad.hi", &[30, 60], &[1, 2], 0.75).unwrap();
    let err = format!("{:#}", f.verify(&bad).err().expect("no top code"));
    assert!(err.contains("top code"), "{err}");
    assert!(!hi_is_verified(&bad, &f.base).unwrap());
}

#[test]
fn setting_b_priming_invariant_is_checked_before_a_stamp_is_issued() {
    let f = b_fixture();
    // Valid: both high postings sit on the base's two top-code postings (docids 30 and 60).
    let ok = f.write("ok.hi", &[30, 60], &[1, 3], 0.75).unwrap();
    f.verify(&ok).unwrap();
    // Sol's example: the same high codes attached to low-score documents (code 0 in the base).
    // Everything else about the file is structurally valid, so only the invariant rejects it.
    for (name, docs) in [
        ("low-score.hi", [33u32, 63]),
        ("one-low.hi", [30, 63]),
        ("absent.hi", [31, 60]),
    ] {
        let path = f.write(name, &docs, &[1, 3], 0.75).unwrap();
        let err = format!("{:#}", f.verify(&path).err().expect(name));
        assert!(err.contains("priming invariant"), "{name}: {err}");
        assert!(!hi_is_verified(&path, &f.base).unwrap(), "{name}: stamped");
        // The unstamped open decodes too, so the violation cannot slip in that way either.
        let err = format!("{:#}", HiIndex::open(&path, &f.base).err().expect(name));
        assert!(err.contains("priming invariant"), "{name}: {err}");
        assert!(HiIndex::open_verified(&path, &f.base).is_err());
    }
}

#[test]
fn setting_b_residual_codebooks_must_be_valid() {
    let f = b_fixture();
    // The writer refuses a range whose implied points collapse or reach zero.
    // At 8 bits (the shipped width) a range of 5 subnormal units collapses; at the fixture's 2 bits
    // 1 and 3 units do.
    let mut pts = Vec::new();
    assert!(implied_linear_points(f32::from_bits(5), 8, &mut pts).is_err());
    implied_linear_points(0.75, 2, &mut pts).unwrap();
    assert_eq!(pts, [0.1875, 0.375, 0.5625, 0.75]);
    for bad in [f32::from_bits(1), f32::from_bits(3)] {
        let name = format!("bad{}.hi", bad.to_bits());
        let err = format!("{:#}", f.write(&name, &[30, 60], &[1, 3], bad).unwrap_err());
        assert!(err.contains("residual codebook"), "{bad}: {err}");
    }
    // A file edited after writing is rejected structurally, before any decode or stamp.
    let ok = f.write("ok.hi", &[30, 60], &[1, 3], 0.75).unwrap();
    let mut bytes = fs::read(&ok).unwrap();
    let sections = HiSections::new(3, 1);
    let at = sections.lexicon + 12;
    bytes[at..at + 4].copy_from_slice(&f32::from_bits(3).to_bits().to_le_bytes());
    let edited = f.dir.path().join("edited.hi");
    fs::write(&edited, bytes).unwrap();
    let err = format!(
        "{:#}",
        HiIndex::open(&edited, &f.base).err().expect("collapsed")
    );
    assert!(err.contains("residual codebook"), "{err}");
    assert!(f.verify(&edited).is_err());
    // Setting A has no implied codebook, so the same tiny maximum is not a codebook question.
}

#[test]
fn clip_fraction_must_be_at_least_two() {
    let f = b_fixture();
    for p in [0, 1] {
        let params = HiParams { p, ..f.params() };
        let sink = FileSink::create(&f.dir.path().join(format!("p{p}.hi"))).unwrap();
        assert!(HiWriter::new(sink, params, &[0]).is_err(), "p = {p}");
    }
}

/// Two verified bases with the same header, lexicon and length whose postings differ (the codes
/// of two postings of one block swapped), and a setting A sidecar built for the first.
fn twin_bases() -> (TempDir, LsxIndex, LsxIndex, PathBuf) {
    let dir = TempDir::new("hi-twin");
    let layout = Layout {
        num_docs: 1000,
        num_terms: 1,
        block: 4,
        bits: 2,
        packing: Packing::Fixed,
        per_term_scope: false,
    };
    let row = vec![1.0, 2.0, 3.0, 4.0];
    let docs = vec![10, 20, 30, 40];
    let one = write_base(
        &dir.path().join("one.lsx"),
        layout,
        row.clone(),
        &[(docs.clone(), vec![0, 3, 1, 2])],
    );
    let two = write_base(
        &dir.path().join("two.lsx"),
        layout,
        row,
        &[(docs, vec![0, 1, 3, 2])],
    );
    assert_eq!(
        one.identity(),
        two.identity(),
        "the identity cannot tell them apart"
    );
    let params = HiParams {
        mode: ClipMode::A,
        b_high: 2,
        block: 4,
        packing: Packing::Fixed,
        p: 2,
        l_min: 3,
        num_docs: 1000,
        num_terms: 1,
        base: one.identity(),
    };
    let path = dir.path().join("one.hi");
    let mut w = HiWriter::new(FileSink::create(&path).unwrap(), params, &[0]).unwrap();
    // Cap code 1 (2.0): the postings above it in `one` are docids 20 (code 3) and 40 (code 2).
    w.write_term(&[20, 40], &[3, 2], 4.0, 2.0).unwrap();
    w.finish().unwrap();
    (dir, one, two, path)
}

#[test]
fn a_stamp_is_bound_to_the_exact_base_file() {
    let (dir, one, two, hi) = twin_bases();
    hi_verify(&hi, &one, &|_, _| Ok(())).unwrap();
    assert!(hi_is_verified(&hi, &one).unwrap());
    HiIndex::open_verified(&hi, &one).unwrap();
    // The twin shares header, lexicon and length, so the structural bind accepts it, but the
    // stamp was issued for the first file only.
    assert!(!hi_is_verified(&hi, &two).unwrap());
    let err = format!(
        "{:#}",
        HiIndex::open_verified(&hi, &two).err().expect("twin")
    );
    assert!(err.contains("different base file"), "{err}");
    // The same bytes under a new inode (a copy) are a different file too.
    let copy = dir.path().join("copy.lsx");
    fs::copy(dir.path().join("one.lsx"), &copy).unwrap();
    let copy = LsxIndex::open(&copy).unwrap();
    assert!(HiIndex::open_verified(&hi, &copy).is_err());
    // Stamping the twin needs its own verification.
    hi_verify(&hi, &two, &|_, _| Ok(())).unwrap();
    HiIndex::open_verified(&hi, &two).unwrap();
    assert!(HiIndex::open_verified(&hi, &one).is_err());
}

#[test]
fn a_stamp_is_issued_only_after_the_setting_a_rederivation() {
    let (_dir, one, _two, hi) = twin_bases();
    let err = format!(
        "{:#}",
        hi_verify(&hi, &one, &|_, _| anyhow::bail!("rule differs"))
            .err()
            .expect("rejected")
    );
    assert!(err.contains("rule differs"), "{err}");
    assert!(!hi_is_verified(&hi, &one).unwrap());
    // `hi_verify_with` without a stamp request decodes but never stamps.
    hi_verify_with(
        &hi,
        &one,
        None,
        |_| Ok((|_: DecodedBlock<'_>| Ok(()), ())),
        |_, ()| Ok(()),
    )
    .unwrap();
    assert!(!hi_is_verified(&hi, &one).unwrap());
}
