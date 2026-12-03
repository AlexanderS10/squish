//! Query planning over a clipped layout: a base `.lsx` plus its `.hi` sidecar (Phase 3 spec §6).
//!
//! A clipped term contributes two cursors, **low** (over the base list) and **high** (over the
//! sidecar list), with their own LUTs and bounds; MaxScore treats them as independent lists.
//! Tie-break keys are `2·term` (low, and every unclipped term) and `2·term + 1` (high).
//!
//! * **Setting A** (exact control): the fixed-point scale comes from the *original* term maxima
//!   alone, so it equals the unclipped plan's. With the base LUT `lut` and cap code `cc`:
//!   `low[c] = lut[min(c, cc)]` (bound `lut[cc]`), `high[c] = lut[c] − lut[cc]` (bound
//!   `lut[max] − lut[cc]`), and `low + high == lut` as integers for every code, so scores equal
//!   the unclipped base's bit for bit.
//! * **Setting B**: the base already holds the capped values. The scale comes from the low and the
//!   high bound of each clipped term as separate [`BoundItem`]s (`U_low` and `R`); the low LUT is
//!   built from the base codebook and the high LUT from
//!   [`quantize::codebook::implied_linear_points`] of `R`.
//! * **Zero-bound high lists** (setting A): when the cap and the maximum round to the same
//!   fixed-point score (`ub_high == 0`), the high cursor and LUT are never built; the planner
//!   tells the plan ([`Plan::note_skipped_zero_ub`]) so `QueryStats::dropped_zero_ub` is exact.
//! * **Priming** (`prime_k`, spec §5): `thr0 = max { ub_low(t) : t clipped, |H(t)| ≥ k }`. Each of
//!   the `≥ k` high documents scores at least `ub_low(t)` (its low code is the term's top low
//!   code in both settings; `verify --hi` establishes it for setting B), so a document bounded below
//!   `thr0` cannot enter the top `k`.

use crate::fixed::{BoundItem, choose_scale, push_clip_a_high, push_clip_a_low, push_lut};
use crate::lsx_engine::{LsxCursor, max_code};
use crate::lsx_search::Plan;
use anyhow::{Context, Result, ensure};
use common::TermId;
use index::lsx::{ClipMode, HiIndex, HiList, List, LsxIndex};
use quantize::codebook::implied_linear_points;

/// A clipped layout: the sidecar to read next to the base, and whether to prime MaxScore.
#[derive(Clone, Copy)]
pub struct ClipOpts<'a> {
    /// The verified sidecar of the base.
    pub hi: &'a HiIndex,
    /// Threshold priming (MaxScore only).
    pub prime: bool,
}

/// What planning one query learned, besides the plan itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanInfo {
    /// Fixed-point scale exponent `s`.
    pub scale_exp: i32,
    /// LUT entries clamped from 0 to 1.
    pub lut_clamped: u32,
    /// Query terms outside the vocabulary or with empty lists.
    pub skipped: u32,
    /// Query terms that are clipped.
    pub clipped_terms: u32,
    /// `Σ df` of the high cursors.
    pub high_postings: u64,
}

struct Term<'a> {
    id: TermId,
    w: f32,
    list: List<'a>,
    points: &'a [f32],
    mc: usize,
    high: Option<HiList<'a>>,
}

/// Reusable planner scratch.
#[derive(Default)]
pub struct ClipScratch<'a> {
    items: Vec<BoundItem>,
    terms: Vec<Term<'a>>,
    lut: Vec<u32>,
    points: Vec<f32>,
}

fn cursor<'a, const COUNT: bool>(
    pool: &mut Vec<LsxCursor<'a, COUNT>>,
    list: List<'a>,
) -> LsxCursor<'a, COUNT> {
    match pool.pop() {
        Some(mut c) => {
            c.reset(list);
            c
        }
        None => LsxCursor::new(list),
    }
}

/// Builds the fixed-point plan of one query over the clipped layout (`base` + `hi`) into `plan`
/// (cleared first; cursors come from and return to `pool`). Unknown or empty terms are skipped.
/// With `prime_k = Some(k)`, sets the MaxScore priming bound for depth `k`.
pub fn plan_query_clipped<'a, const COUNT: bool>(
    base: &'a LsxIndex,
    hi: &'a HiIndex,
    prime_k: Option<usize>,
    terms: &[(TermId, f32)],
    plan: &mut Plan<LsxCursor<'a, COUNT>>,
    pool: &mut Vec<LsxCursor<'a, COUNT>>,
    scratch: &mut ClipScratch<'a>,
) -> Result<PlanInfo> {
    let ClipScratch {
        items,
        terms: planned,
        lut,
        points: hp,
    } = scratch;
    plan.clear_into(pool);
    items.clear();
    planned.clear();
    let mode = hi.mode();
    let mut info = PlanInfo::default();
    for &(id, w) in terms {
        let list = match base.list(id) {
            Some(l) if l.df > 0 => l,
            _ => {
                info.skipped += 1;
                continue;
            }
        };
        let points = base
            .points(id)
            .with_context(|| format!("no codebook for term {id}"))?;
        let mc = max_code(points, list.max_value).with_context(|| {
            format!(
                "term {id}: max_value {} is not a codebook point",
                list.max_value
            )
        })?;
        let high = hi.list(id);
        items.push(BoundItem {
            w,
            u: list.max_value,
        });
        if let (Some(h), ClipMode::B) = (&high, mode) {
            items.push(BoundItem { w, u: h.max_value });
        }
        planned.push(Term {
            id,
            w,
            list,
            points,
            mc,
            high,
        });
    }
    info.scale_exp = choose_scale(items)?;
    let s = info.scale_exp;
    let mut thr0 = 0u32;
    for t in planned.iter() {
        let key = 2 * t.id as u64;
        plan.add_orig_cost(t.list.df as u64);
        let Some(h) = &t.high else {
            plan.push_built(cursor(pool, t.list), key, t.mc, |luts| {
                info.lut_clamped += push_lut(t.w, t.points, t.mc, s, luts)?;
                Ok(())
            })?;
            continue;
        };
        info.clipped_terms += 1;
        // The low cursor's bound `ub_low` (priming, below) is read right after pushing it.
        let low_at = plan.len();
        match mode {
            ClipMode::A => {
                let cc = max_code(t.points, h.cap_value).with_context(|| {
                    format!("term {}: cap {} is not a codebook point", t.id, h.cap_value)
                })?;
                ensure!(
                    cc < t.mc,
                    "term {}: cap code {cc} is not below the maximum code {}",
                    t.id,
                    t.mc
                );
                lut.clear();
                info.lut_clamped += push_lut(t.w, t.points, t.mc, s, lut)?;
                plan.push_built(cursor(pool, t.list), key, cc, |luts| {
                    push_clip_a_low(lut, cc, luts);
                    Ok(())
                })?;
                if lut[t.mc] == lut[cc] {
                    // `ub_high == 0` (the cap and maximum round to the same fixed-point score):
                    // the high list could never add to a score, so build neither its LUT nor its
                    // cursor, and count it as the zero-bound drop it would have been.
                    plan.note_skipped_zero_ub();
                } else {
                    plan.push_built(cursor(pool, h.list), key + 1, t.mc, |luts| {
                        push_clip_a_high(lut, cc, luts);
                        Ok(())
                    })?;
                    // Counted only for high lists that are actually scored.
                    info.high_postings += h.df as u64;
                }
            }
            ClipMode::B => {
                plan.push_built(cursor(pool, t.list), key, t.mc, |luts| {
                    info.lut_clamped += push_lut(t.w, t.points, t.mc, s, luts)?;
                    Ok(())
                })?;
                implied_linear_points(h.max_value, hi.b_high().into(), hp)?;
                plan.push_built(cursor(pool, h.list), key + 1, hp.len() - 1, |luts| {
                    info.lut_clamped += push_lut(t.w, hp, hp.len() - 1, s, luts)?;
                    Ok(())
                })?;
                info.high_postings += h.df as u64;
            }
        }
        // `Some(0)` primes nothing: a top-0 query has no threshold to establish.
        if let Some(k) = prime_k.filter(|&k| k > 0)
            && h.df as usize >= k
        {
            thr0 = thr0.max(plan.ub[low_at]);
        }
    }
    if thr0 > 0 {
        plan.set_thr0(thr0)?;
    }
    Ok(info)
}

#[cfg(test)]
mod tests;
