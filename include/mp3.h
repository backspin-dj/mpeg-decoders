/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Portable, zero-allocation C11 MPEG-1/2/2.5 Layer III (MP3) floating-point decoder.
 *
 * Derived from CC0 1.0 (public domain) `lieff/minimp3` (commit ea99364), stripped to Layer III
 * only, hardened against malformed bitstreams, upgraded with circular QMF state (zero per-granule
 * state copy), zero-subband IMDCT skipping, shared `mpeg_pow43` LUT (zero runtime divisions),
 * pipelined synthesis, and optional fused 24-bit little-endian stereo PCM packing.
 *
 * Zero heap allocation, zero static mutable state, zero interrupt disabling.
 */
#ifndef MPEG_MP3_H
#define MPEG_MP3_H

#include <stdint.h>

#include "mpeg_platform.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum output samples per channel in one MP3 frame (MPEG-1 Layer III). */
#define MPEG_MP3_MAX_FRAME_SAMPLES 1152u

/** Maximum Layer III bit-reservoir lookback (bytes), padded to 512 for 8-byte alignment. */
#define MPEG_MP3_RESERVOIR_BYTES 511u
#define MPEG_MP3_RESERVOIR_BUF_BYTES 512u

/** Maximum single-frame Layer III payload supported (covers 320 kbps + free format). */
#define MPEG_MP3_MAX_PAYLOAD_BYTES 2304u

/** Guard bytes after `maindata` so the bitreader can never read past the buffer on corrupt data. */
#define MPEG_MP3_MAINDATA_GUARD_BYTES 16u

/** Decode status codes reported in `mpeg_mp3_frame_info.status`. */
enum mpeg_mp3_status {
    /** A complete frame was decoded into the output buffer. */
    MPEG_MP3_OK = 0u,
    /** No complete valid Layer III frame was found in the input slice. */
    MPEG_MP3_NEED_DATA = 1u,
    /** Valid frame header, but bit reservoir had fewer bytes than `main_data_begin` (output is silence). */
    MPEG_MP3_LOST_FRAME = 2u,
    /** Frame header found, but side info or payload was invalid (output is silence, state reset). */
    MPEG_MP3_BAD_FRAME = 3u
};

/**
 * Per-stream persistent MP3 decoder state (6,936 bytes, 8-byte aligned, pointer-free).
 * Calling `mpeg_mp3_init` resets a stream cleanly.
 */
struct mpeg_mp3_state {
    /** Folded IMDCT overlap history: 2 channels x 32 subbands x 9 symmetric floats (2,304 B). */
    MPEG_ALIGNED(8) float mdct_overlap[2][9u * 32u];
    /** Circular 16-row QMF synthesis history: 16 rows x 64 floats (4,096 B). */
    float qmf_state[16][64];
    /** Current ring head row in `0..15` (advanced by `+2 mod 16` per 2-slot synthesis call). */
    uint32_t qmf_head;
    /** Valid bytes currently held in `reserv_buf` (`0..511`). */
    uint32_t reserv;
    /** Free-format frame payload length in bytes, or 0 for standard bitrate frames. */
    uint32_t free_format_bytes;
    /** Last accepted 4-byte frame header (`header[0] == 0xff` when locked). */
    uint8_t header[4];
    /** Bit reservoir carried into the next frame (up to 511 bytes + 1 padding byte). */
    uint8_t reserv_buf[MPEG_MP3_RESERVOIR_BUF_BYTES];
    /** Last non-zero IMDCT subband count per channel from previous granule (`0..32`), for zero-skip. */
    uint8_t prev_active_bands[2];
    uint8_t pad[6];
};

/**
 * Shared per-call scratch buffer (9,984 bytes, 8-byte aligned, pointer-free).
 * Carries nothing between decode calls; any number of active streams may share one instance.
 */
struct mpeg_mp3_scratch {
    /** Reassembled bit reservoir + current frame main data + zeroed guard tail (2,832 B). */
    MPEG_ALIGNED(8)
    uint8_t maindata[MPEG_MP3_RESERVOIR_BUF_BYTES + MPEG_MP3_MAX_PAYLOAD_BYTES + MPEG_MP3_MAINDATA_GUARD_BYTES];
    /** Per-granule spectral / time-slot buffer: 2 channels x 576 floats (4,608 B). */
    float grbuf[2][576];
    /** Short-block reorder temp & synthesis tile scratch: 576 floats (2,304 B). */
    float work[576];
    /** Decoded scalefactors for one granule-channel (160 B). */
    float scf[40];
    /** Intensity stereo positions per channel (80 B). */
    uint8_t ist_pos[2][40];
};

/** Metadata reported for each decode call (32 bytes, 8-byte aligned, pointer-free). */
struct mpeg_mp3_frame_info {
    /** Total input bytes consumed (leading skipped bytes + frame length). */
    MPEG_ALIGNED(8) uint32_t frame_bytes;
    /** Byte offset in the input slice where the frame header began. */
    uint32_t frame_offset;
    /** Decoded (or concealed silent) samples per channel: 0, 576, or 1,152. */
    uint32_t samples_per_channel;
    /** Channel count in the frame: 1 (mono) or 2 (stereo). */
    uint32_t channels;
    /** Sample rate in Hz (8,000 to 48,000). */
    uint32_t sample_rate_hz;
    /** Frame bitrate in kbps (0 for free format). */
    uint32_t bitrate_kbps;
    /** `enum mpeg_mp3_status` value. */
    uint32_t status;
    uint32_t reserved;
};

/** Initialises (or resets) an MP3 decoder state. */
void mpeg_mp3_init(struct mpeg_mp3_state *state);

/**
 * Finds and decodes one Layer III frame from `mp3[0..mp3_bytes]` into planar binary32 buffers
 * `left[0..samples_per_channel]` and (optional) `right[0..samples_per_channel]` at nominal ±1.0.
 *
 * - For mono frames, if `right != NULL`, `left` is duplicated into `right`.
 * - If `left == NULL`, no synthesis runs; `info` still reports frame location, size, and format.
 * - On `MPEG_MP3_LOST_FRAME` or `MPEG_MP3_BAD_FRAME` with a valid frame size, `left`/`right` are
 *   zeroed for `info->samples_per_channel` frames so callers receive clean silence.
 *
 * Returns `info->samples_per_channel` (0 if `MPEG_MP3_NEED_DATA`).
 */
uint32_t mpeg_mp3_decode_planar(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, const uint8_t *mp3,
                                uint32_t mp3_bytes, float *left, float *right, struct mpeg_mp3_frame_info *info);

/**
 * Finds and decodes one Layer III frame directly into interleaved signed 24-bit little-endian
 * stereo PCM (6 bytes/frame: L24 then R24).
 *
 * By default (`MPEG_PCM24_HEADROOM_SHIFT == 0`), nominal `[-1.0, +1.0)` maps to full-scale signed
 * 24-bit `[-2^23, 2^23 - 1]` (clamped, NaN mapped to 0, truncated toward zero). Setting
 * `MPEG_PCM24_HEADROOM_SHIFT` to `N` scales by `2^(23 - N)` to preserve `6*N` dB of headroom.
 *
 * Mono frames duplicate the mono channel into both L24 and R24.
 * `pcm_out` must hold at least `MPEG_MP3_MAX_FRAME_SAMPLES * 6` (6,912) bytes.
 * On `MPEG_MP3_LOST_FRAME` or `MPEG_MP3_BAD_FRAME`, writes `samples_per_channel * 6` zero bytes.
 *
 * Returns `info->samples_per_channel` (0 if `MPEG_MP3_NEED_DATA`).
 */
uint32_t mpeg_mp3_decode_pcm24(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, const uint8_t *mp3,
                               uint32_t mp3_bytes, uint8_t *pcm_out, struct mpeg_mp3_frame_info *info);

/* Layout checks verified across all supported C11 / TI CGT toolchains. */
MPEG_STATIC_ASSERT(sizeof(struct mpeg_mp3_state) == 6936u, "mpeg_layout_check_mp3_state");
MPEG_STATIC_ASSERT(MPEG_ALIGNOF(struct mpeg_mp3_state) == 8u, "mpeg_align_check_mp3_state");
MPEG_STATIC_ASSERT(sizeof(struct mpeg_mp3_scratch) == 9984u, "mpeg_layout_check_mp3_scratch");
MPEG_STATIC_ASSERT(MPEG_ALIGNOF(struct mpeg_mp3_scratch) == 8u, "mpeg_align_check_mp3_scratch");
MPEG_STATIC_ASSERT(sizeof(struct mpeg_mp3_frame_info) == 32u, "mpeg_layout_check_mp3_info");
MPEG_STATIC_ASSERT(MPEG_ALIGNOF(struct mpeg_mp3_frame_info) == 8u, "mpeg_align_check_mp3_info");

#ifdef __cplusplus
}
#endif

#endif
