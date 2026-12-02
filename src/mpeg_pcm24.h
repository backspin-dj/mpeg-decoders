/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Internal (not installed) packer from planar floats to signed 24-bit little-endian interleaved
 * stereo, shared by `mp3.c` and `aac.c`. Scaling, clamping and NaN handling come from the
 * `MPEG_PCM24_*` macros in `mpeg_platform.h`.
 *
 * The including `.c` file must define `MPEG_PCM24_CODE_SECTION` (its codec's code section) first,
 * so each codec keeps its packer in its own TI linker section.
 */
#ifndef MPEG_PCM24_H
#define MPEG_PCM24_H

#include <stdint.h>

#include "mpeg_platform.h"

#ifndef MPEG_PCM24_CODE_SECTION
#error "define MPEG_PCM24_CODE_SECTION before including mpeg_pcm24.h"
#endif

MPEG_ALWAYS_INLINE(mpeg_pcm24_pack_sample)
static inline uint32_t mpeg_pcm24_pack_sample(float sample)
{
    float number = (sample == sample) ? sample : 0.0f;
    float under_max = (number < MPEG_PCM24_MOST) ? number : MPEG_PCM24_MOST;
    float clamped = (under_max > MPEG_PCM24_LEAST) ? under_max : MPEG_PCM24_LEAST;
    return (uint32_t)(int32_t)(clamped * MPEG_PCM24_SCALE) & MPEG_PCM24_MASK;
}

MPEG_CODE_SECTION(MPEG_PCM24_CODE_SECTION)
static void mpeg_pcm24_pack_bytewise(uint8_t *restrict to, const float *restrict left, const float *restrict right,
                                     uint32_t frames)
{
    uint32_t f;

    for (f = 0u; f < frames; f++) {
        uint8_t *p = to + f * 6u;
        uint32_t l = mpeg_pcm24_pack_sample(left[f]);
        uint32_t r = mpeg_pcm24_pack_sample(right[f]);

        p[0] = (uint8_t)(l);
        p[1] = (uint8_t)(l >> 8u);
        p[2] = (uint8_t)(l >> 16u);
        p[3] = (uint8_t)(r);
        p[4] = (uint8_t)(r >> 8u);
        p[5] = (uint8_t)(r >> 16u);
    }
}

/**
 * Packs `frames` stereo float frames into signed 24-bit little-endian interleaved output, using
 * aligned `STDW` (`mpeg_store_dw`) for 4-frame groups. A byte-wise head brings `to` to an 8-byte
 * boundary (`misalign / 2` frames, as 6 * head == -misalign mod 8 for even `misalign`), and a
 * byte-wise tail covers the remainder; an odd `to` can never reach alignment, so it is all byte-wise.
 */
MPEG_CODE_SECTION(MPEG_PCM24_CODE_SECTION)
static void mpeg_pcm24_pack(uint8_t *restrict to, const float *restrict left, const float *restrict right,
                            uint32_t frames)
{
    uint32_t misalign = (uint32_t)((uintptr_t)to & 7u);
    uint32_t head = misalign >> 1u;
    uint32_t groups;
    uint32_t grouped_end;
    uint32_t f;

    if ((misalign & 1u) != 0u || head > frames) {
        mpeg_pcm24_pack_bytewise(to, left, right, frames);
        return;
    }

    mpeg_pcm24_pack_bytewise(to, left, right, head);

    groups = (frames - head) >> 2u;
    grouped_end = head + (groups << 2u);
    MPEG_NASSERT(((uintptr_t)(to + head * 6u) & 7u) == 0u);
    for (f = head; f < grouped_end; f += 4u) {
        uint8_t *g = to + f * 6u;
        uint32_t l0 = mpeg_pcm24_pack_sample(left[f + 0u]);
        uint32_t r0 = mpeg_pcm24_pack_sample(right[f + 0u]);
        uint32_t l1 = mpeg_pcm24_pack_sample(left[f + 1u]);
        uint32_t r1 = mpeg_pcm24_pack_sample(right[f + 1u]);
        uint32_t l2 = mpeg_pcm24_pack_sample(left[f + 2u]);
        uint32_t r2 = mpeg_pcm24_pack_sample(right[f + 2u]);
        uint32_t l3 = mpeg_pcm24_pack_sample(left[f + 3u]);
        uint32_t r3 = mpeg_pcm24_pack_sample(right[f + 3u]);

        mpeg_store_dw(g, l0 | (r0 << 24u), (r0 >> 8u) | (l1 << 16u));
        mpeg_store_dw(g + 8u, (l1 >> 16u) | (r1 << 8u), l2 | (r2 << 24u));
        mpeg_store_dw(g + 16u, (r2 >> 8u) | (l3 << 16u), (l3 >> 16u) | (r3 << 8u));
    }

    mpeg_pcm24_pack_bytewise(to + grouped_end * 6u, left + grouped_end, right + grouped_end, frames - grouped_end);
}

#endif
