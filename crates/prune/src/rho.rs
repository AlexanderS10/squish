//! Exact retained-posting budgets in integer percent.

use anyhow::{Result, ensure};
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rho(u8);

impl Rho {
    pub fn new(percent: u8) -> Result<Self> {
        ensure!(percent <= 100, "retention percent {percent} exceeds 100");
        Ok(Self(percent))
    }

    pub fn percent(self) -> u8 {
        self.0
    }

    pub fn retained(self, postings: u64) -> u64 {
        (u128::from(postings) * u128::from(self.0) / 100) as u64
    }

    pub fn removed(self, postings: u64) -> u64 {
        postings - self.retained(postings)
    }
}

impl FromStr for Rho {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::new(s.parse()?)
    }
}
