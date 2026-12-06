//! Deterministic tie-breaking independent of document order.

pub fn splitmix64(x: u64) -> u64 {
    let z = x.wrapping_add(0x9E3779B97F4A7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn posting_hash(seed: u64, t: u32, d: u32) -> u64 {
    splitmix64(seed ^ ((u64::from(t) << 32) | u64::from(d)))
}
