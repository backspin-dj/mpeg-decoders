/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Shared x^(4/3) requantisation table and reciprocal-table fallback for MPEG-1/2/2.5 Layer III
 * (MP3) and MPEG-2/4 AAC-LC. Uses zero runtime library divisions on C674x.
 */
#ifndef MPEG_POW43_H
#define MPEG_POW43_H

#include <stdint.h>

#include "mpeg_platform.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Entries covered directly by lookup: 0..256 inclusive (257 floats = 1,028 bytes). */
#define MPEG_POW43_TABLE_LEN 257u

extern const float mpeg_pow43_table[MPEG_POW43_TABLE_LEN];

/**
 * Largest magnitude `mpeg_pow43` takes: MP3's `15 + (2^13 - 1)` with 13 linbits. AAC's is 8,191
 * (`AAC_MAX_QUANT`), which its decoder checks, pulses included, before calling.
 */
#define MPEG_POW43_MAX_INPUT 8206u

/** The fallback's divisors are `64 * k` for `k = 16..128` (113 floats = 452 bytes). */
#define MPEG_POW43_RECIPROCALS_FIRST 16u
#define MPEG_POW43_RECIPROCALS_LEN 113u

extern const float mpeg_pow43_reciprocals[MPEG_POW43_RECIPROCALS_LEN];

/* The fallback's divisor is `x` rounded to a multiple of 64, `(x + 32) >> 6` sixty-fours (`x >= 1024`;
 * a smaller `x` is scaled by 8 first), so the largest input's must be the table's last: 8,206 rounds
 * to 128, while 8,224 would round to 129, past it. */
MPEG_STATIC_ASSERT(((MPEG_POW43_MAX_INPUT + 32u) >> 6u) - MPEG_POW43_RECIPROCALS_FIRST
                       == MPEG_POW43_RECIPROCALS_LEN - 1u,
                   "mpeg_pow43_reciprocals_cover_max_input");

/**
 * Returns |x|^(4/3) for `x` in `0..MPEG_POW43_MAX_INPUT` (8,206); a larger `x` reads past
 * `mpeg_pow43_reciprocals`, so every caller bounds it first. For x <= 256 this is a single table
 * load; for larger values it uses a second-order Taylor expansion around the nearest multiple of 64,
 * multiplying by a `mpeg_pow43_reciprocals` load (no RTS `__c6xabi_divf`, and no estimate that
 * would differ between the host and the C674x).
 */
static inline float mpeg_pow43(uint32_t x)
{
    if (x < MPEG_POW43_TABLE_LEN) {
        return mpeg_pow43_table[x];
    }
    {
        float mult = 256.0f;
        uint32_t scaled = x;
        uint32_t sign;
        uint32_t base;
        float frac;

        if (scaled < 1024u) {
            mult = 16.0f;
            scaled <<= 3u;
        }
        sign = (2u * scaled) & 64u;
        base = (scaled & ~63u) + sign;
        frac = (float)((int32_t)(scaled & 63u) - (int32_t)sign)
               * mpeg_pow43_reciprocals[(base >> 6u) - MPEG_POW43_RECIPROCALS_FIRST];
        return mpeg_pow43_table[(scaled + sign) >> 6u] * (1.0f + frac * (1.333333373f + frac * 0.222222224f)) * mult;
    }
}

#ifdef __cplusplus
}
#endif

#endif
