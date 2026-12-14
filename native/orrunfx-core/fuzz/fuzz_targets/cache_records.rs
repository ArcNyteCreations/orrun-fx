// SPDX-License-Identifier: GPL-3.0-or-later
//! Records with valid checksums and fuzzer-chosen kinds, headers and payloads through the frame cache scan,
//! so hostile headers reach the parsing logic (flipped bytes alone stop at the CRC). The reader's own use of
//! header fields (`raw`, `shape`, `shuffle` in `CacheReader::read`) gets a target with backlog B10's fix.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|records: Vec<(u8, Vec<u8>, Vec<u8>)>| {
    orrunfx_core::fuzzing::cache_scan_records(&records);
});
