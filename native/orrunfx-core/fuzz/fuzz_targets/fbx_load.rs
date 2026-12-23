// SPDX-License-Identifier: GPL-3.0-or-later
//! Arbitrary bytes as an FBX file, read as `fbx_scene` reads one: a scene or an error, no crash and no hang.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    orrunfx_core::fuzzing::fbx_load(data);
});
