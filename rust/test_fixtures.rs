// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Thomas Geraghty

//! Shared offline audio test fixtures parsed directly from `tests/fixtures/test_fixtures.h`, keeping a
//! single zero-duplication source of truth for both C11 and Rust tests.

const FIXTURES_HEADER: &str = include_str!("../tests/fixtures/test_fixtures.h");

/// Parses a `static const uint8_t <name>[...] = { 0x.., ... };` array from `tests/fixtures/test_fixtures.h`.
pub fn load_fixture(name: &str) -> Vec<u8> {
    let needle = format!("static const uint8_t {name}[");
    let start = FIXTURES_HEADER
        .find(&needle)
        .unwrap_or_else(|| panic!("fixture `{name}` not found in tests/fixtures/test_fixtures.h"));
    let rest = &FIXTURES_HEADER[start..];
    let brace_open = rest
        .find('{')
        .unwrap_or_else(|| panic!("missing opening brace for `{name}`"));
    let brace_close = rest[brace_open + 1..]
        .find('}')
        .unwrap_or_else(|| panic!("missing closing brace for `{name}`"));
    let body = &rest[brace_open + 1..brace_open + 1 + brace_close];

    let mut out = Vec::new();
    for token in body.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let hex = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or_else(|| panic!("expected hex byte in `{name}`, got `{trimmed}`"));
        let byte = u8::from_str_radix(hex, 16)
            .unwrap_or_else(|e| panic!("invalid hex `{trimmed}` in `{name}`: {e}"));
        out.push(byte);
    }
    assert!(
        !out.is_empty(),
        "fixture `{name}` parsed as empty byte vector"
    );
    out
}

pub fn mp3_stereo_44k_128() -> Vec<u8> {
    load_fixture("fixture_mp3_stereo_44k_128")
}

pub fn mp3_stereo_44k_320() -> Vec<u8> {
    load_fixture("fixture_mp3_stereo_44k_320")
}

pub fn mp3_stereo_44k_vbr() -> Vec<u8> {
    load_fixture("fixture_mp3_stereo_44k_vbr")
}

pub fn mp3_mono_44k_64() -> Vec<u8> {
    load_fixture("fixture_mp3_mono_44k_64")
}

pub fn mp3_mpeg25_8k_mono() -> Vec<u8> {
    load_fixture("fixture_mp3_mpeg25_8k_mono")
}

pub fn aac_stereo_44k_128() -> Vec<u8> {
    load_fixture("fixture_aac_stereo_44k_128")
}

pub fn aac_stereo_48k_256() -> Vec<u8> {
    load_fixture("fixture_aac_stereo_48k_256")
}

pub fn aac_mono_44k_64() -> Vec<u8> {
    load_fixture("fixture_aac_mono_44k_64")
}
