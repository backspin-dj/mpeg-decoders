# mpeg-decoders

[![Crates.io](https://img.shields.io/crates/v/backspin-mpeg-decoders.svg)](https://crates.io/crates/backspin-mpeg-decoders)
[![Docs.rs](https://docs.rs/backspin-mpeg-decoders/badge.svg)](https://docs.rs/backspin-mpeg-decoders)
[![CI](https://github.com/backspin-dj/mpeg-decoders/actions/workflows/ci.yml/badge.svg)](https://github.com/backspin-dj/mpeg-decoders/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Zero-allocation, strict C11 **MP3** (MPEG-1/2/2.5 Layer III) and **AAC-LC** audio decoders with safe Rust bindings, built for embedded, real-time, and desktop audio pipelines (ARM, x86-64, RISC-V, MCUs with FPU, DSPs, and WebAssembly).

## Key Properties

- **Zero heap allocations & zero mutable globals** - all per-stream state and per-call scratch memory is caller-owned and statically sized.
- **Pointer-free, 8-byte-aligned structs** - decoder state (`mpeg_mp3_state`, `mpeg_aac_state`) can be placed in static SRAM, DMA-friendly arenas, or copied verbatim; a single shared scratch buffer (`mpeg_mp3_scratch`, `mpeg_aac_scratch`) can serve any number of concurrent streams.
- **Zero `libm` / FP division calls** - requantisation shares a compact 1,480-byte `x^(4/3)` lookup + reciprocal table (257 + 113 `float`s) (`src/mpeg_pow43.c`), avoiding slow float divisions and ensuring repeatable output across architectures.
- **Portable C11 with lightweight compiler intrinsics** - pure scalar C11 with zero external dependencies, using GCC/Clang builtins (`__builtin_clz`, `__builtin_bitreverse32`) when available, a portable C11 fallback for any standard compiler, and an optional TI C6000 DSP backend (`__TI_COMPILER_VERSION__`).
- **Strict ISO C11** - compiles cleanly with `-std=c11 -Wall -Wextra -Wpedantic -Werror -fno-common -ffp-contract=off` plus zero-runtime signed-overflow and divide-by-zero traps; headers are also C++17 compatible.
- **Dual output paths** - normalised planar `float` (`[-1.0, +1.0]`) as the primary API, plus an optional fused signed 24-bit little-endian stereo PCM packer (`pcm24`, 6 bytes/sample frame) with configurable headroom shift (`MPEG_PCM24_HEADROOM_SHIFT`).

## Supported Formats & Non-Goals

| Codec | Supported | Explicit Non-Goals |
| --- | --- | --- |
| **MP3** (`include/mp3.h`) | MPEG-1 (32 / 44.1 / 48 kHz), MPEG-2 (16 / 22.05 / 24 kHz), MPEG-2.5 (8 / 11.025 / 12 kHz) Layer III; mono, stereo, joint stereo (M/S & intensity stereo); CBR, VBR, free-format; bit reservoir, CRC skip, sync resynchronisation, silent concealment on lost/bad frames. | MPEG Layer I and Layer II; ID3 / container demuxing. |
| **AAC-LC** (`include/aac.h`) | Mono (`ID_SCE`) and stereo (`ID_CPE`) MPEG-2/4 AAC Low Complexity (object type 2); all 13 ISO sampling rates (7,350–96,000 Hz); ADTS framing (7-byte & 9-byte CRC, resync) and raw `raw_data_block()` access units (e.g. from MP4/M4A); Sine & KBD windows (`ONLY_LONG`, `LONG_START`, `EIGHT_SHORT`, `LONG_STOP`), M/S, Intensity Stereo, TNS, PNS, pulse tool; clean skipping of `ID_FIL`, `ID_DSE`, `ID_PCE`. | AAC Main, SSR, LTP, SBR / HE-AAC, PS / HE-AACv2; multi-channel (>2 ch / 5.1); multi-block ADTS (`num_raw_data_blocks > 0`); MP4/M4A container demuxing. |

## Memory Footprint

Measured on TI CGT `cl6x` (`-mv6740 -O3 --abi=eabi`) and verified statically via `MPEG_STATIC_ASSERT` across host and DSP builds:

| Component | `.text` (Code) | `.const` (Tables) | Per-Stream State | Shared Scratch |
| --- | ---: | ---: | ---: | ---: |
| **MP3** (`mp3.c`) | 27,232 B (7,153 insns) | 7,312 B | 6,936 B (`mpeg_mp3_state`) | 9,984 B (`mpeg_mp3_scratch`) |
| **AAC-LC** (`aac.c`) | 28,128 B (7,498 insns) | 25,896 B | 8,200 B (`mpeg_aac_state`) | 24,800 B (`mpeg_aac_scratch`) |
| **Shared `x^(4/3)`** (`mpeg_pow43.c`) | *(inlined)* | 1,480 B | - | - |

All state and scratch structs have 8-byte alignment and contain no internal pointers. Multiple decoders (e.g. multi-deck or stem playback) require only one `mpeg_mp3_scratch` / `mpeg_aac_scratch` per thread/core.

## Accuracy & Embedded Benchmark Example

- **ISO/IEC 11172-4 & 14496-4 24-bit Conformance**: Both decoders meet full 24-bit accuracy (`RMS < 2^-15 / sqrt(12) ≈ −101.1 dBFS`, `peak < 2^-14 ≈ 6.10e-5`). Differential checks against `ffmpeg` measure **−153.6 to −160.8 dBFS** RMS error on full-length conformance streams (and −135 to −152 dBFS across multi-rate synthetic sweeps, transients, TNS, M/S, IS, and Apple AudioToolbox `aac_at` bitstreams).
- **Cross-Architecture Determinism**: With `-ffp-contract=off` and matching IEEE-754 rounding/flush-to-zero settings (e.g. ARM64 `FE_TOWARDZERO` + `FPCR.FZ = 1`), desktop and embedded targets produce bit-identical output.
- **Reference Embedded Hardware Benchmark (TMS320C6747 DSP @ 451.584 MHz)**:
  - **Dynamic instructions / frame**: AAC-LC **133.3k** (raw AU planar) / **144.8k** (ADTS planar) / **173.6k** (ADTS fused `pcm24`); MP3 320 kbps **253.4k** (planar) / **286.6k** (fused `pcm24`).
  - **Measured silicon cycles / frame**: MP3 **90.7k–109.0k** (<1% CPU at 44.1 kHz); AAC-LC **52.1k–97.1k** (<1% CPU at 44.1 kHz); **0** interrupt hold-offs (`DINT`/`RINT`).

## Quick Start

### C11

```c
#include <stdint.h>
#include "mp3.h"
#include "aac.h"

static struct mpeg_mp3_state mp3_state;
static struct mpeg_mp3_scratch mp3_scratch;
static float left[MPEG_MP3_MAX_FRAME_SAMPLES];
static float right[MPEG_MP3_MAX_FRAME_SAMPLES];
static uint8_t pcm24[MPEG_MP3_MAX_FRAME_SAMPLES * 6u];

void decode_mp3_stream(const uint8_t *buf, uint32_t len)
{
    uint32_t pos = 0u;
    mpeg_mp3_init(&mp3_state);

    while (pos < len) {
        struct mpeg_mp3_frame_info info;
        uint32_t samples = mpeg_mp3_decode_planar(
            &mp3_state, &mp3_scratch, buf + pos, len - pos, left, right, &info);
        if (info.status == MPEG_MP3_NEED_DATA || info.frame_bytes == 0u) {
            break;
        }
        pos += info.frame_bytes;
        /* Consume `samples` planar floats in `left[0..samples]` and `right[0..samples]`. */
        (void)samples;
    }
}

void decode_mp3_frame_pcm24(const uint8_t *buf, uint32_t len)
{
    struct mpeg_mp3_frame_info info;
    mpeg_mp3_init(&mp3_state);
    uint32_t samples = mpeg_mp3_decode_pcm24(
        &mp3_state, &mp3_scratch, buf, len, pcm24, &info);
    /* Consume `samples * 6` bytes of interleaved signed 24-bit LE stereo PCM in `pcm24`. */
    (void)samples;
}
```

See [examples/decode_frame.c](examples/decode_frame.c) for a complete runnable MP3 + AAC-LC example.

### Rust

Add `backspin-mpeg-decoders` to your `Cargo.toml`:

```toml
[dependencies]
backspin-mpeg-decoders = "0.1"
```

```rust
use backspin_mpeg_decoders::{
    AAC_FRAME_SAMPLES, AacDecoder, AacScratch, AacStatus,
    MP3_MAX_FRAME_SAMPLES, Mp3Decoder, Mp3Scratch, Mp3Status,
};

fn decode_mp3_first_frame(data: &[u8]) {
    let mut decoder = Mp3Decoder::new();
    let mut scratch = Mp3Scratch::new();
    let mut left = [0.0f32; MP3_MAX_FRAME_SAMPLES];
    let mut right = [0.0f32; MP3_MAX_FRAME_SAMPLES];

    let info = decoder.decode_planar(&mut scratch, data, &mut left, &mut right);
    if info.status == Mp3Status::Ok {
        let _pcm_l = &left[..info.samples_per_channel];
        let _pcm_r = &right[..info.samples_per_channel];
    }
}

fn decode_aac_adts_pcm24(adts: &[u8]) {
    let mut decoder = AacDecoder::new();
    let mut scratch = AacScratch::new();
    let mut pcm24 = [0u8; AAC_FRAME_SAMPLES * 6];

    let info = decoder.decode_adts_pcm24(&mut scratch, adts, &mut pcm24);
    if info.status == AacStatus::Ok {
        let _bytes = &pcm24[..info.samples_per_channel * 6];
    }
}
```

## Building, Testing & Fuzzing

### CMake

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/decode_frame
```

Options:
- `-DBUILD_TESTING=ON|OFF` - build and register `test_c_api` (default `ON`).
- `-DMPEG_DECODERS_BUILD_EXAMPLES=ON|OFF` - build `examples/decode_frame.c` (default `ON`).
- `-DMPEG_DECODERS_PCM24_HEADROOM_SHIFT=0` - right-shift bits for `pcm24` scaling (default `0`, see below).

### Make

```sh
make            # builds build/libmpeg_decoders.a
make test       # builds and runs standalone C11 API test suite
make example    # builds and runs examples/decode_frame.c
make fuzz       # compiles & runs standalone ASan+UBSan fuzzers (default 50,000 iters)
make clean
```

### Cargo (Rust)

```sh
cargo test                     # 100% offline unit tests + doctests (no ffmpeg required)
cargo test -- --ignored        # extended live ffmpeg ISO 24-bit conformance suite
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

### ASan + UBSan Fuzzing

Both [tests/fuzz/fuzz_mp3.c](tests/fuzz/fuzz_mp3.c) and [tests/fuzz/fuzz_aac.c](tests/fuzz/fuzz_aac.c) implement `LLVMFuzzerTestOneInput` (for libFuzzer) and a standalone mutational fuzzer (`-DFUZZ_STANDALONE`) that allocates exact-length heap buffers so ASan catches any 1-byte over-read:

```sh
# Standalone ASan + UBSan mutational fuzzer (500,000 iterations each)
make FUZZ_CC=clang FUZZ_ITERS=500000 fuzz

# Or with libFuzzer directly
clang -O2 -g -std=c11 -fsanitize=fuzzer,address,undefined -Iinclude -Isrc \
    tests/fuzz/fuzz_mp3.c src/mpeg_pow43.c src/mp3.c -o fuzz_mp3_lf
./fuzz_mp3_lf -max_total_time=60
```

### Regenerating AAC Tables

`src/aac_tables.h` is deterministically generated from ISO/IEC 14496-3 Subpart 4 formulas and Huffman tables by [scripts/gen_aac_tables.py](scripts/gen_aac_tables.py):

```sh
python3 scripts/gen_aac_tables.py /tmp/aac_tables.h
diff -u src/aac_tables.h /tmp/aac_tables.h
```

## Embedded Integration & Optional TI C6000 Backend

Add `src/mpeg_pow43.c`, `src/mp3.c`, and `src/aac.c` directly to any C11 build with `-Iinclude -Isrc`. No `libm` or dynamic allocator is required.

On GCC and Clang (ARM, x86-64, RISC-V, WebAssembly), `include/mpeg_platform.h` automatically uses `__builtin_clz` and `__builtin_bitreverse32` when available, falling back to portable C11 on other compilers.

If you are building with TI's C6000 CGT (`cl6x`), an optional backend activates automatically under `__TI_COMPILER_VERSION__`:

```sh
cl6x -mv6740 -O3 --c11 --abi=eabi --interrupt_threshold=1000 -Iinclude -Isrc \
    src/mpeg_pow43.c src/mp3.c src/aac.c
```

### Overridable Linker Sections

When compiling with TI CGT (`__TI_COMPILER_VERSION__`), code and read-only tables are placed in dedicated sections that you can map in your linker command file (e.g., L2 SRAM vs external DDR). Every section name can be overridden via `-D` macros in `include/mpeg_platform.h`:

| Macro | Default Section | Purpose |
| --- | --- | --- |
| `MPEG_MP3_CODE_SECTION` | `".text:mpeg_mp3"` | MP3 decoder functions |
| `MPEG_MP3_CONST_SECTION` | `".const:mpeg_mp3"` | MP3 read-only LUTs |
| `MPEG_AAC_CODE_SECTION` | `".text:mpeg_aac"` | AAC-LC decoder functions |
| `MPEG_AAC_CONST_SECTION` | `".const:mpeg_aac"` | AAC-LC read-only LUTs |
| `MPEG_POW43_CONST_SECTION` | `".const:mpeg_pow43"` | Shared `x^(4/3)` + reciprocal LUTs |

Define `-DMPEG_NO_CUSTOM_SECTIONS` to disable all custom section attributes and fall back to standard `.text` / `.const`.

### Configuring `pcm24` Headroom (`MPEG_PCM24_HEADROOM_SHIFT`)

The fused 24-bit packers (`mpeg_mp3_decode_pcm24`, `mpeg_aac_decode_adts_pcm24`) scale planar `float` samples by `2^(23 - MPEG_PCM24_HEADROOM_SHIFT)` and clamp to `[-2^23, 2^23 - 1]` (mapping NaN to `0` and truncating toward zero):

- **`MPEG_PCM24_HEADROOM_SHIFT=0` (default)**: Standard full-scale signed 24-bit PCM (`[-1.0, +1.0)` → `[-8,388,608, +8,388,607]`).
- **`MPEG_PCM24_HEADROOM_SHIFT=1`**: Scales by `2^22` (`[-2.0, +2.0)` → `[-8,388,608, +8,388,607]`), preserving **6 dB of digital headroom** for downstream mixing/DSP pipelines while keeping the exact fast aligned `STDW` packing path.

## Patent Notice

While this software is licensed under the Apache License, Version 2.0, implementations of the **MPEG-4 AAC** (ISO/IEC 14496-3) standard may be covered by third-party patents in certain jurisdictions. The Apache 2.0 patent licence granted by contributors applies only to patent claims licensable by those contributors and does not convey any third-party MPEG-4 AAC patent rights. Commercial distribution or deployment of products incorporating the AAC decoder may require a separate patent licence (for example, from [Via LA](https://www.via-la.com/) or the respective patent holders).

Core MPEG-1/2 Layer III (MP3) patents have expired worldwide.

## License & Attribution

Licensed under the **Apache License, Version 2.0** - see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- Originally developed as part of the [Backspin](https://github.com/backspin-dj) project.
- The MP3 Layer III decoder (`src/mp3.c`, `include/mp3.h`, `src/mp3_tables.h`) is derived from [`lieff/minimp3`](https://github.com/lieff/minimp3) (commit `ea99364`), dedicated to the public domain under CC0 1.0 Universal.
- The AAC-LC decoder (`src/aac.c`, `include/aac.h`, `src/aac_tables.h`, `scripts/gen_aac_tables.py`) is an original clean-room implementation of ISO/IEC 14496-3 Subpart 4.
