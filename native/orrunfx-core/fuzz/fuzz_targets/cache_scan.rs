// SPDX-License-Identifier: GPL-3.0-or-later
//! Arbitrary bytes through the frame cache scan (src/cache.rs `scan`), the first thing `CacheReader` does
//! with a file that may be damaged by a crash or come from someone else.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    orrunfx_core::fuzzing::cache_scan(data);
});
