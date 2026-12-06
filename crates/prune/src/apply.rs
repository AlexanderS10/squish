//! In-place stable compaction of a grid and measurement of the removed postings.

use crate::{
    Cut, LevelValues,
    hash::posting_hash,
    select::Priorities,
    stats::{DECILES, Retention},
};
use anyhow::{Result, ensure};
use index::grid::GridIndex;

#[derive(Clone, Copy, Debug, Default)]
pub struct ApplyOptions {
    /// Also check the output grid in release builds.
    pub validate: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ApplyStats {
    pub postings_before: u64,
    pub retained_postings: u64,
    pub removed_postings: u64,
    pub removed_raw_mass: f64,
    pub emptied_lists: u64,
    /// Documents that had postings before this step and have none after it.
    pub emptied_documents: u64,
    pub docid_deciles: [Retention; DECILES],
    pub tie_docid_deciles: [Retention; DECILES],
    pub(crate) removed_terms: Vec<TermRemoval>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TermRemoval {
    pub term: u32,
    pub count: u64,
    pub mass: f64,
}

/// Applies a cut produced using the same grid, factors, level values, and seed.
/// The grid and supplied codebooks are assumed to obey their structural invariants.
pub fn apply_in_place(
    grid: &mut GridIndex,
    factors: &[f64],
    values: LevelValues<'_>,
    seed: u64,
    cut: &Cut,
) -> Result<ApplyStats> {
    apply_in_place_with_options(grid, factors, values, seed, cut, ApplyOptions::default())
}

pub fn apply_in_place_with_options(
    grid: &mut GridIndex,
    factors: &[f64],
    values: LevelValues<'_>,
    seed: u64,
    cut: &Cut,
    options: ApplyOptions,
) -> Result<ApplyStats> {
    apply_with_hash(grid, factors, values, cut, options, |t, d| {
        posting_hash(seed, t, d)
    })
}

pub(crate) fn apply_with_hash(
    grid: &mut GridIndex,
    factors: &[f64],
    values: LevelValues<'_>,
    cut: &Cut,
    options: ApplyOptions,
    hash: impl Fn(u32, u32) -> u64,
) -> Result<ApplyStats> {
    let validate = cfg!(any(debug_assertions, test)) || options.validate;
    // Validate factors and codebooks even when nothing is removed (review F5).
    let priorities = Priorities::new(grid, factors, values)?;
    let Some((tau, cutoff_hash, cutoff_term, cutoff_doc)) = cut.k_star else {
        ensure!(*cut == Cut::default(), "invalid empty cut");
        if validate {
            grid.validate()?;
        }
        let mut stats = empty_stats(grid.num_postings());
        for &d in &grid.docids {
            let bin = &mut stats.docid_deciles[decile(d, grid.num_docs)];
            bin.before += 1;
            bin.retained += 1;
        }
        return Ok(stats);
    };

    ensure!(
        tau.is_finite()
            && tau >= 0.0
            && tau.to_bits() == cut.tau.to_bits()
            && cutoff_term < grid.num_terms()
            && cutoff_doc < grid.num_docs,
        "invalid cutoff key"
    );
    let (docs, levels) = grid.list(cutoff_term);
    let cutoff = docs.binary_search(&cutoff_doc).ok();
    ensure!(
        cutoff.is_some_and(|i| {
            let raw = grid.term_values(cutoff_term)[levels[i] as usize];
            priorities.term(cutoff_term as usize).of(raw).to_bits() == tau.to_bits()
        }) && hash(cutoff_term, cutoff_doc) == cutoff_hash,
        "cutoff key does not match a posting in the grid"
    );
    let mut stats = empty_stats(grid.num_postings());
    let mut doc_counts = vec![0u32; grid.num_docs as usize];
    for &d in &grid.docids {
        doc_counts[d as usize] += 1;
    }
    for (d, &count) in doc_counts.iter().enumerate() {
        stats.docid_deciles[decile(d as u32, grid.num_docs)].before += u64::from(count);
    }

    let (mut write_post, mut write_value) = (0, 0);
    // u32 leaves room for the sentinel even when all 65,536 u16 levels are in use.
    const UNUSED: u32 = u32::MAX;
    let mut remap = Vec::new();

    for t in 0..grid.num_terms() as usize {
        // Only earlier starts have been overwritten. These are still the original boundaries.
        let post_end = grid.offsets[t + 1] as usize;
        let value_end = grid.value_offsets[t + 1] as usize;
        let post_start = grid.offsets[t] as usize;
        let value_start = grid.value_offsets[t] as usize;
        let kept_start = write_post;
        let kept_values_start = write_value;
        let range = priorities
            .term(t)
            .tie_levels(&grid.values[value_start..value_end], tau);

        if range.end == 0 {
            // Every priority in the list exceeds the cutoff.
            if write_post != post_start {
                grid.docids.copy_within(post_start..post_end, write_post);
                grid.levels.copy_within(post_start..post_end, write_post);
            }
            write_post += post_end - post_start;
        } else {
            remap.clear();
            remap.resize(value_end - value_start, UNUSED);
            let mut mass = 0.0;
            for i in post_start..post_end {
                let (d, level) = (grid.docids[i], grid.levels[i] as usize);
                let remove = if range.contains(&level) {
                    let bin = &mut stats.tie_docid_deciles[decile(d, grid.num_docs)];
                    bin.before += 1;
                    let remove =
                        (hash(t as u32, d), t as u32, d) <= (cutoff_hash, cutoff_term, cutoff_doc);
                    bin.retained += u64::from(!remove);
                    remove
                } else {
                    level < range.start
                };

                if remove {
                    mass += f64::from(grid.values[value_start + level]);
                    let count = &mut doc_counts[d as usize];
                    *count -= 1;
                    stats.emptied_documents += u64::from(*count == 0);
                } else {
                    grid.docids[write_post] = d;
                    grid.levels[write_post] = level as u16;
                    remap[level] = 0;
                    write_post += 1;
                }
            }
            let removed = (post_end - post_start) - (write_post - kept_start);
            if removed > 0 {
                stats.removed_terms.push(TermRemoval {
                    term: t as u32,
                    count: removed as u64,
                    mass,
                });
                stats.removed_raw_mass += mass;
                stats.emptied_lists += u64::from(write_post == kept_start);

                for (level, new_level) in remap.iter_mut().enumerate() {
                    if *new_level != UNUSED {
                        *new_level = (write_value - kept_values_start) as u32;
                        grid.values[write_value] = grid.values[value_start + level];
                        write_value += 1;
                    }
                }
                for level in &mut grid.levels[kept_start..write_post] {
                    *level = remap[*level as usize] as u16;
                }
            }
        }

        if write_post - kept_start == post_end - post_start {
            if write_value != value_start {
                grid.values.copy_within(value_start..value_end, write_value);
            }
            write_value += value_end - value_start;
        }
        grid.offsets[t] = kept_start as u64;
        grid.value_offsets[t] = kept_values_start as u64;
    }

    *grid
        .offsets
        .last_mut()
        .expect("valid grid has an initial offset") = write_post as u64;
    *grid
        .value_offsets
        .last_mut()
        .expect("valid grid has an initial value offset") = write_value as u64;
    grid.docids.truncate(write_post);
    grid.levels.truncate(write_post);
    grid.values.truncate(write_value);

    for (d, count) in doc_counts.into_iter().enumerate() {
        stats.docid_deciles[decile(d as u32, grid.num_docs)].retained += u64::from(count);
    }
    stats.retained_postings = write_post as u64;
    stats.removed_postings = stats.postings_before - stats.retained_postings;
    if validate {
        grid.validate()?;
    }
    Ok(stats)
}

fn decile(docid: u32, num_docs: u32) -> usize {
    (u64::from(docid) * DECILES as u64 / u64::from(num_docs)) as usize
}

fn empty_stats(postings: u64) -> ApplyStats {
    ApplyStats {
        postings_before: postings,
        retained_postings: postings,
        removed_postings: 0,
        removed_raw_mass: 0.0,
        emptied_lists: 0,
        emptied_documents: 0,
        docid_deciles: [Retention::default(); DECILES],
        tie_docid_deciles: [Retention::default(); DECILES],
        removed_terms: Vec::new(),
    }
}
