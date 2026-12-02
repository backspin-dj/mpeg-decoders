// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Thomas Geraghty

//! Compiles the portable C11 MPEG audio decoders (`mpeg_pow43`, `mp3`, and `aac`) with strict
//! C11 compliance (`-pedantic -fno-common -ffp-contract=off`, plus `-Werror` in CI) and zero-runtime signed
//! integer overflow and integer divide-by-zero traps.

#![deny(unsafe_code)]

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=include");
    println!("cargo::rerun-if-changed=src");
    println!("cargo::rerun-if-changed=rust/test_dsp_arith.c");
    println!("cargo::rerun-if-env-changed=CI");
    println!("cargo::rustc-check-cfg=cfg(has_dsp_arith)");

    let warnings_as_errors = std::env::var_os("CI").is_some();

    let mut build = cc::Build::new();
    build
        .include("include")
        .include("src")
        .file("src/mpeg_pow43.c")
        .file("src/mp3.c")
        .file("src/aac.c")
        .std("c11")
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(warnings_as_errors);

    let compiler = build.get_compiler();
    if compiler.is_like_gnu() || compiler.is_like_clang() {
        build
            .flag("-fno-common")
            .flag("-ffp-contract=off")
            .flag("-pedantic")
            .flag("-fsanitize=signed-integer-overflow,integer-divide-by-zero")
            .flag(if compiler.is_like_clang() {
                "-fsanitize-trap=signed-integer-overflow,integer-divide-by-zero"
            } else {
                "-fsanitize-undefined-trap-on-error"
            });
    }

    build.compile("mpeg_decoders_c");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if (compiler.is_like_gnu() || compiler.is_like_clang())
        && matches!(target_arch.as_str(), "aarch64" | "x86_64" | "x86")
    {
        println!("cargo::rustc-cfg=has_dsp_arith");
        let mut arith = cc::Build::new();
        arith
            .include("include")
            .file("rust/test_dsp_arith.c")
            .std("c11")
            .warnings(true)
            .extra_warnings(true)
            .warnings_into_errors(warnings_as_errors)
            .flag("-fno-common")
            .flag("-ffp-contract=off");
        arith.compile("mpeg_decoders_test_arith");
    }
}
