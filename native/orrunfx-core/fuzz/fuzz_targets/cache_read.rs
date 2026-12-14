// SPDX-License-Identifier: GPL-3.0-or-later
//! Array parts with valid checksums and fuzzer-chosen `raw`, `row0`, `shuffle`, codec and payload, through
//! `CacheReader::read`'s size checks (backlog B10) and its decoder. Every array must decode to exactly the size
//! its checked headers add up to, or be refused: no panic, no allocation the headers can't back. Raw bytes
//! (crash-damaged files) go through the same reader as `cache_read` input too.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: (Vec<orrunfx_core::fuzzing::FuzzPart>, Vec<u8>)| {
    orrunfx_core::fuzzing::cache_read_records(&input.0);
    orrunfx_core::fuzzing::cache_read(&input.1);
});
