//! Peak resident set size of the current process.

/// Peak RSS in **bytes** (`getrusage(RUSAGE_SELF).ru_maxrss`; bytes on macOS, KiB on Linux).
/// Returns 0 if the syscall fails.
#[allow(unsafe_code)]
pub fn peak_rss_bytes() -> u64 {
    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `ru` points to writable memory of the right size; getrusage only writes to it.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return 0;
    }
    // SAFETY: the struct was zero-initialised (valid for plain-integer fields) and getrusage
    // succeeded, so it is fully initialised.
    let ru = unsafe { ru.assume_init() };
    let m = ru.ru_maxrss.max(0) as u64;
    if cfg!(target_os = "macos") {
        m
    } else {
        m * 1024
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rss_is_positive() {
        assert!(super::peak_rss_bytes() > 0);
    }
}
