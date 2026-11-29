//! Inverted index and the parallel two-pass counting inversion.
//!
//! # Algorithm
//!
//! 1. Split the doc-id space into `C` contiguous chunks (`C ~ 4 x threads`, capped so that the
//!    two `C x V` `u32` work arrays stay under 512 MiB even for multi-million-term vocabularies).
//! 2. **Pass 1** (parallel over chunks): `count[c][t]` = number of postings of term `t` in chunk
//!    `c`.
//! 3. Sequentially turn the counts into per-chunk *relative* write cursors
//!    `cursor[c][t] = sum_{c' < c} count[c'][t]` and `end[c][t] = cursor[c][t] + count[c][t]`,
//!    and take the prefix sum of the per-term totals to get `offsets`.
//! 4. Allocate `docids` / `weights` **once** with their exact final length.
//! 5. **Pass 2** (parallel over chunks): write each posting at
//!    `offsets[t] + cursor[c][t]++`. Chunk `c` owns, for each term, the index range
//!    `[offsets[t] + cursor0[c][t], offsets[t] + end[c][t])`; these ranges are disjoint for
//!    different chunks, so the scatter needs no synchronization. Because chunks are ascending
//!    doc ranges and each chunk visits docs in ascending order, every posting list comes out
//!    sorted by doc id without any sort step.
//! 6. An O(P) parallel validation pass checks sortedness, weights `> 0` and offsets.
//!
//! The `ForwardSource` must return identical data in both passes; if it does not, the per-write
//! bound check `cursor < end` turns the violation into a panic (never into an out-of-bounds or
//! overlapping write).

use crate::forward::ForwardSource;
use anyhow::{Result, bail};
use common::{DocId, TermId};
use rayon::prelude::*;
use std::time::Instant;

/// Raw `f32` inverted index (CSR over terms).
#[derive(Clone, Debug, Default)]
pub struct InvertedIndex {
    /// Exclusive upper bound on doc ids.
    pub num_docs: u32,
    /// Length `V + 1`; term `t` owns `[offsets[t], offsets[t + 1])`.
    pub offsets: Vec<u64>,
    pub docids: Vec<DocId>,
    pub weights: Vec<f32>,
}

impl InvertedIndex {
    pub fn num_terms(&self) -> u32 {
        (self.offsets.len().saturating_sub(1)) as u32
    }

    pub fn num_postings(&self) -> u64 {
        self.docids.len() as u64
    }

    /// Posting list of `t`: parallel `(docids, weights)` slices, docids strictly ascending.
    pub fn list(&self, t: TermId) -> (&[DocId], &[f32]) {
        let (lo, hi) = (
            self.offsets[t as usize] as usize,
            self.offsets[t as usize + 1] as usize,
        );
        (&self.docids[lo..hi], &self.weights[lo..hi])
    }

    /// Checks every structural invariant in parallel (O(P)).
    pub fn validate(&self) -> Result<()> {
        let v = self.num_terms() as usize;
        if self.offsets.first() != Some(&0) {
            bail!("offsets must start at 0");
        }
        if self.docids.len() != self.weights.len()
            || self.offsets.last().copied() != Some(self.docids.len() as u64)
        {
            bail!("offsets / array lengths inconsistent");
        }
        (0..v).into_par_iter().try_for_each(|t| -> Result<()> {
            let (lo, hi) = (self.offsets[t], self.offsets[t + 1]);
            if lo > hi {
                bail!("term {t}: offsets decrease");
            }
            let (d, w) = self.list(t as TermId);
            if let Some(&last) = d.last()
                && last >= self.num_docs
            {
                bail!("term {t}: doc id {last} >= num_docs {}", self.num_docs);
            }
            if d.windows(2).any(|p| p[0] >= p[1]) {
                bail!("term {t}: docids not strictly ascending");
            }
            if w.iter().any(|&x| !(x.is_finite() && x > 0.0)) {
                bail!("term {t}: non-finite or non-positive weight");
            }
            Ok(())
        })
    }
}

/// Budget (entries) for each of the two `C x V` `u32` work arrays: 64 Mi entries = 256 MiB each.
const WORK_ENTRIES: usize = 64 << 20;

/// Pointer wrapper allowing disjoint parallel writes into a pre-sized buffer.
struct SyncPtr<T>(*mut T);

// SAFETY: the pointer is only used through `write`, whose callers guarantee that concurrent
// calls target distinct indices (see the pass-2 comment); `T: Send` values are moved into the
// buffer, never aliased.
#[allow(unsafe_code)]
unsafe impl<T: Send> Send for SyncPtr<T> {}
// SAFETY: as above; sharing the wrapper itself between threads only enables the disjoint
// `write` calls.
#[allow(unsafe_code)]
unsafe impl<T: Send> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// # Safety
    /// `idx` must be in bounds of the allocation behind the pointer and no other thread may
    /// access index `idx` concurrently.
    #[allow(unsafe_code)]
    #[inline(always)]
    unsafe fn write(&self, idx: usize, val: T) {
        // SAFETY: forwarded to the caller's contract.
        unsafe { self.0.add(idx).write(val) }
    }
}

/// Number of complete passes [`invert`] makes over its `ForwardSource` (count + scatter).
/// Sources that count dropped postings while visiting must divide by this.
pub const INVERT_PASSES: u64 = 2;

/// Inverts `src` with the default number of chunks (`4 x rayon threads`, memory-capped).
///
/// Panics if the source violates its contract (see [`ForwardSource`]).
pub fn invert<S: ForwardSource + ?Sized>(src: &S) -> InvertedIndex {
    let v = src.num_terms() as usize;
    let cap = (WORK_ENTRIES / v.max(1)).max(1);
    invert_with_chunks(src, (4 * rayon::current_num_threads()).min(cap))
}

/// [`invert`] with an explicit chunk count (clamped to `1..=num_docs`); used by tests.
pub fn invert_with_chunks<S: ForwardSource + ?Sized>(src: &S, chunks: usize) -> InvertedIndex {
    let t0 = Instant::now();
    let n = src.num_docs();
    let v = src.num_terms() as usize;
    if v == 0 || n == 0 {
        return InvertedIndex {
            num_docs: n,
            offsets: vec![0; v + 1],
            docids: Vec::new(),
            weights: Vec::new(),
        };
    }
    let c = chunks.clamp(1, n as usize);
    let bounds: Vec<u32> = (0..=c)
        .map(|i| ((n as u64 * i as u64) / c as u64) as u32)
        .collect();
    eprintln!("[invert] {n} docs, {v} terms, {c} chunks");

    // Pass 1: per-chunk term counts.
    let mut cursor = vec![0u32; c * v];
    cursor.par_chunks_mut(v).enumerate().for_each(|(ci, cnt)| {
        src.visit_range(bounds[ci]..bounds[ci + 1], &mut |_d, terms, _w| {
            for &t in terms {
                cnt[t as usize] += 1;
            }
        });
    });
    eprintln!(
        "[invert] pass 1 (count) done at {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    // Counts -> relative cursors / ends, and per-term totals.
    let mut end = vec![0u32; c * v];
    let mut total = vec![0u32; v];
    for ci in 0..c {
        let row = &mut cursor[ci * v..(ci + 1) * v];
        let erow = &mut end[ci * v..(ci + 1) * v];
        for ((r, tot), e) in row.iter_mut().zip(total.iter_mut()).zip(erow.iter_mut()) {
            let cnt = *r;
            *r = *tot;
            *tot += cnt;
            *e = *tot;
        }
    }
    let mut offsets = Vec::with_capacity(v + 1);
    let mut acc = 0u64;
    offsets.push(0);
    for &d in &total {
        acc += d as u64;
        offsets.push(acc);
    }
    drop(total);
    let np = acc as usize;
    eprintln!(
        "[invert] {np} postings; allocating {:.2} GB",
        np as f64 * 8e-9
    );

    // Exact, one-time allocation (zeroed lazily by the OS).
    let mut docids = vec![0u32; np];
    let mut weights = vec![0f32; np];
    let dptr = SyncPtr(docids.as_mut_ptr());
    let wptr = SyncPtr(weights.as_mut_ptr());

    // Pass 2: scatter.
    cursor
        .par_chunks_mut(v)
        .zip(end.par_chunks(v))
        .enumerate()
        .for_each(|(ci, (cur, endrow))| {
            let (dptr, wptr, offsets) = (&dptr, &wptr, &offsets);
            src.visit_range(bounds[ci]..bounds[ci + 1], &mut |d, terms, ws| {
                assert_eq!(terms.len(), ws.len(), "source yielded ragged row");
                for (&t, &w) in terms.iter().zip(ws) {
                    let t = t as usize;
                    let r = cur[t];
                    assert!(
                        r < endrow[t],
                        "forward source yielded more postings for term {t} in pass 2 than in pass 1"
                    );
                    cur[t] = r + 1;
                    let pos = offsets[t] as usize + r as usize;
                    // SAFETY: `r < endrow[t]` and `endrow[t] <= total[t]` (the term's df), so
                    // `pos < offsets[t + 1] <= np` is in bounds. Chunk `ci` exclusively owns the
                    // relative range `[cursor0[ci][t], endrow[t])` of term `t`, these ranges are
                    // disjoint across chunks by construction (`end[ci] == cursor0[ci + 1]`), and
                    // within a chunk `cur[t]` strictly increases, so no index is written twice.
                    #[allow(unsafe_code)]
                    unsafe {
                        dptr.write(pos, d);
                        wptr.write(pos, w);
                    }
                }
            });
        });
    assert!(
        cursor.par_iter().zip(end.par_iter()).all(|(a, b)| a == b),
        "forward source yielded fewer postings in pass 2 than in pass 1"
    );
    drop((cursor, end));
    eprintln!(
        "[invert] pass 2 (scatter) done at {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let idx = InvertedIndex {
        num_docs: n,
        offsets,
        docids,
        weights,
    };
    if let Err(e) = idx.validate() {
        panic!("inverted index failed validation: {e:#}");
    }
    eprintln!(
        "[invert] validated; total {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::ForwardCsr;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn random_forward(seed: u64, docs: usize, terms: u32) -> ForwardCsr {
        let mut rng = Rng(seed);
        let rows: Vec<Vec<(TermId, f32)>> = (0..docs)
            .map(|_| {
                let n = (rng.next() % 12) as usize; // some empty docs
                let mut row: Vec<(TermId, f32)> = Vec::new();
                for _ in 0..n {
                    let t = (rng.next() % terms as u64) as u32;
                    if row.iter().all(|&(x, _)| x != t) {
                        row.push((t, 0.25 + (rng.next() % 1000) as f32 / 8.0));
                    }
                }
                row
            })
            .collect();
        ForwardCsr::from_docs(&rows, terms)
    }

    /// Obviously-correct reference inversion.
    fn naive(f: &ForwardCsr) -> Vec<Vec<(u32, f32)>> {
        let mut lists = vec![Vec::new(); f.num_terms as usize];
        for d in 0..f.doc_offsets.len() - 1 {
            for i in f.doc_offsets[d] as usize..f.doc_offsets[d + 1] as usize {
                lists[f.terms[i] as usize].push((d as u32, f.weights[i]));
            }
        }
        lists
    }

    #[test]
    fn matches_naive_for_many_chunk_counts() {
        for (seed, docs, terms) in [(1, 0, 5), (2, 1, 3), (3, 57, 9), (4, 400, 40), (5, 1000, 3)] {
            let f = random_forward(seed, docs, terms);
            let want = naive(&f);
            for chunks in [1, 2, 3, 7, 16, 5000] {
                let idx = invert_with_chunks(&f, chunks);
                idx.validate().unwrap();
                assert_eq!(idx.num_docs as usize, docs);
                assert_eq!(idx.num_terms(), terms);
                assert_eq!(idx.num_postings(), f.num_postings());
                for t in 0..terms {
                    let (d, w) = idx.list(t);
                    let got: Vec<(u32, f32)> = d.iter().copied().zip(w.iter().copied()).collect();
                    assert_eq!(
                        got, want[t as usize],
                        "seed={seed} chunks={chunks} term={t}"
                    );
                    assert!(d.windows(2).all(|p| p[0] < p[1]));
                }
            }
        }
    }

    #[test]
    fn default_invert_works() {
        let f = random_forward(9, 300, 20);
        let a = invert(&f);
        let b = invert_with_chunks(&f, 1);
        assert_eq!(a.offsets, b.offsets);
        assert_eq!(a.docids, b.docids);
        assert_eq!(a.weights, b.weights);
    }

    #[test]
    fn empty_vocab_or_docs() {
        let f = ForwardCsr::from_docs(&[vec![], vec![]], 0);
        let idx = invert(&f);
        assert_eq!(idx.num_terms(), 0);
        idx.validate().unwrap();
        let g = ForwardCsr::from_docs(&[], 4);
        assert_eq!(invert(&g).num_terms(), 4);
    }

    #[test]
    fn validate_catches_problems() {
        let good = InvertedIndex {
            num_docs: 5,
            offsets: vec![0, 2],
            docids: vec![1, 3],
            weights: vec![1.0, 2.0],
        };
        good.validate().unwrap();
        let mut bad = good.clone();
        bad.docids = vec![3, 1];
        assert!(bad.validate().is_err());
        let mut bad = good.clone();
        bad.weights[1] = 0.0;
        assert!(bad.validate().is_err());
        let mut bad = good.clone();
        bad.docids = vec![1, 7];
        assert!(bad.validate().is_err());
    }

    /// A source that lies in pass 2 must panic, not corrupt memory.
    struct Liar(std::sync::atomic::AtomicU32);
    impl ForwardSource for Liar {
        fn num_docs(&self) -> u32 {
            1
        }
        fn num_terms(&self) -> u32 {
            2
        }
        fn visit_range(
            &self,
            _r: std::ops::Range<u32>,
            f: &mut dyn FnMut(DocId, &[TermId], &[f32]),
        ) {
            let call = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if call == 0 {
                f(0, &[0], &[1.0]);
            } else {
                f(0, &[0, 0], &[1.0, 1.0]);
            }
        }
    }

    #[test]
    #[should_panic(expected = "pass 2")]
    fn inconsistent_source_panics() {
        let _ = invert_with_chunks(&Liar(Default::default()), 1);
    }
}
