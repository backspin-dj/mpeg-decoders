/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Clean-room ISO/IEC 14496-3 Subpart 4 stereo AAC-LC floating-point decoder.
 *
 * Tuned for TI TMS320C674x (`cl6x -mv6740 --abi=eabi -O3 --c11 --interrupt_threshold=1000`) and
 * portable strict C11:
 * - Zero heap allocations, zero mutable globals, zero runtime math calls, zero interrupt hold-offs.
 * - Reuses `mpeg_pow43` (`|x|^(4/3)` LUT + Taylor fallback) and `mpeg_platform.h` (`LDDW`/`STDW`
 *   float-pair intrinsics, single-cycle `_bitr`, and a reciprocal square root matching the host).
 * - IMDCT-2048 via 512-pt DIF radix-4/2 complex FFT and IMDCT-256 via 64-pt DIF radix-4 FFT with
 *   fused bit-reverse + post-twiddle + windowing + overlap-add (no 2,048-float time buffer).
 */
#include "aac.h"

#include <stddef.h>
#include <string.h>

#include "aac_tables.h"
#include "mpeg_pow43.h"

#define MPEG_PCM24_CODE_SECTION MPEG_AAC_CODE_SECTION
#include "mpeg_pcm24.h"

#define AAC_ID_SCE 0u
#define AAC_ID_CPE 1u
#define AAC_ID_DSE 4u
#define AAC_ID_PCE 5u
#define AAC_ID_FIL 6u
#define AAC_ID_END 7u

#define AAC_WIN_ONLY_LONG 0u
#define AAC_WIN_LONG_START 1u
#define AAC_WIN_EIGHT_SHORT 2u

#define AAC_HCB_ZERO 0u
#define AAC_HCB_ESC 11u
#define AAC_HCB_NOISE 13u
#define AAC_HCB_IS2 14u
#define AAC_HCB_IS 15u

/** Largest quantised magnitude ISO/IEC 14496-3 codes: an escape's prefix is at most 8 ones, `2^12 + 4095`. */
#define AAC_MAX_QUANT 8191u
/** Most leading ones an escape's prefix has. */
#define AAC_MAX_ESCAPE_PREFIX 8u

struct aac_bs {
    const uint8_t *ptr;
    const uint8_t *end;
    uint32_t cache;
    int32_t bits_left;
    uint32_t bits_read;
    uint32_t total_bits;
    uint32_t overread;
};

MPEG_ALWAYS_INLINE(aac_bs_init)
static inline void aac_bs_init(struct aac_bs *bs, const uint8_t *buf, uint32_t bytes)
{
    bs->ptr = buf;
    bs->end = (bytes != 0u) ? (buf + bytes) : buf;
    bs->cache = 0u;
    bs->bits_left = 0;
    bs->bits_read = 0u;
    bs->total_bits = bytes * 8u;
    bs->overread = 0u;
}

MPEG_NOINLINE(aac_bs_refill)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_bs_refill(struct aac_bs *bs)
{
    uint32_t cache = bs->cache;
    int32_t bits_left = bs->bits_left;
    const uint8_t *ptr = bs->ptr;
    const uint8_t *end = bs->end;

    if (bits_left <= 16 && (size_t)(end - ptr) >= 2u) {
        uint32_t w2 = ((uint32_t)ptr[0] << 8u) | (uint32_t)ptr[1];
        ptr += 2;
        cache |= w2 << (uint32_t)(16 - bits_left);
        bits_left += 16;
    }
    if (bits_left <= 24 && ptr < end) {
        cache |= (uint32_t)(*ptr++) << (uint32_t)(24 - bits_left);
        bits_left += 8;
    }
    if (bits_left <= 24 && ptr < end) {
        cache |= (uint32_t)(*ptr++) << (uint32_t)(24 - bits_left);
        bits_left += 8;
    }
    bs->cache = cache;
    bs->bits_left = bits_left;
    bs->ptr = ptr;
}

MPEG_NOINLINE(aac_bs_get)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static uint32_t aac_bs_get(struct aac_bs *bs, uint32_t n)
{
    uint32_t val;

    if (n == 0u) {
        return 0u;
    }
    if (bs->bits_left < (int32_t)n) {
        aac_bs_refill(bs);
        if (bs->bits_left < (int32_t)n) {
            bs->overread = 1u;
            bs->bits_read = bs->total_bits;
            bs->bits_left = 0;
            bs->cache = 0u;
            return 0u;
        }
    }
    val = bs->cache >> (32u - n);
    bs->cache <<= n;
    bs->bits_left -= (int32_t)n;
    bs->bits_read += n;
    return val;
}

MPEG_NOINLINE(aac_bs_get1)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static uint32_t aac_bs_get1(struct aac_bs *bs)
{
    uint32_t val;

    if (bs->bits_left < 1) {
        aac_bs_refill(bs);
        if (bs->bits_left < 1) {
            bs->overread = 1u;
            bs->bits_read = bs->total_bits;
            return 0u;
        }
    }
    val = bs->cache >> 31u;
    bs->cache <<= 1u;
    bs->bits_left -= 1;
    bs->bits_read += 1u;
    return val;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_bs_skip(struct aac_bs *bs, uint32_t nbits)
{
    while (nbits > 16u && bs->overread == 0u) {
        (void)aac_bs_get(bs, 16u);
        nbits -= 16u;
    }
    if (nbits > 0u && bs->overread == 0u) {
        (void)aac_bs_get(bs, nbits);
    }
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_bs_align(struct aac_bs *bs)
{
    uint32_t rem = bs->bits_read & 7u;

    if (rem != 0u) {
        (void)aac_bs_get(bs, 8u - rem);
    }
}

/**
 * Decodes one Huffman symbol from `lut`, whose root table is indexed by `root_bits` (the caller's
 * table width: 6 for scalefactors, 8 for spectral codebooks) and whose sub-tables are <= 5 bits.
 * Used for scalefactors and the rare pulse path; `aac_decode_band_float` runs register-cached.
 */
MPEG_NOINLINE(aac_huff_decode)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static uint32_t aac_huff_decode(struct aac_bs *bs, const uint16_t *restrict lut, uint32_t root_bits)
{
    uint32_t cache;
    uint32_t w;
    uint32_t entry;
    uint32_t consumed;

    if (bs->bits_left < 20) {
        aac_bs_refill(bs);
    }
    cache = bs->cache;
    w = root_bits;
    entry = (uint32_t)lut[cache >> (32u - w)];
    consumed = 0u;

    if ((entry & 0x8000u) != 0u) {
        cache <<= w;
        consumed += w;
        w = entry & 7u;
        entry = (uint32_t)lut[((entry >> 3u) & 0x0fffu) + (cache >> (32u - w))];
        while ((entry & 0x8000u) != 0u) {
            cache <<= w;
            consumed += w;
            w = entry & 7u;
            entry = (uint32_t)lut[((entry >> 3u) & 0x0fffu) + (cache >> (32u - w))];
        }
    }

    {
        uint32_t step = (entry >> 10u) & 0x1fu;
        cache <<= step;
        consumed += step;
    }

    if (bs->bits_left < (int32_t)consumed) {
        bs->overread = 1u;
        bs->bits_read = bs->total_bits;
        bs->bits_left = 0;
        bs->cache = 0u;
        return 0u;
    }

    bs->cache = cache;
    bs->bits_left -= (int32_t)consumed;
    bs->bits_read += consumed;
    return entry & 0x03ffu;
}

/** Computes `2^(exp_q / 4.0)` in IEEE-754 binary32 with zero `powf` / RTS calls. */
MPEG_ALWAYS_INLINE(aac_pow2_quarter)
static inline float aac_pow2_quarter(int32_t exp_q)
{
    MPEG_CONST_SECTION(MPEG_AAC_CONST_SECTION)
    static const float g_pow2_q[4] = {
        1.0f,
        1.189207115f,
        1.414213562f,
        1.681792831f,
    };
    int32_t shifted;
    uint32_t rem;
    int32_t q;

    if (exp_q < -504) {
        return 0.0f;
    }
    if (exp_q > 508) {
        exp_q = 508;
    }
    shifted = exp_q + 512;
    rem = (uint32_t)shifted & 3u;
    q = (int32_t)((uint32_t)shifted >> 2u) - 128;
    return mpeg_u32_to_f32((uint32_t)(q + 127) << 23u) * g_pow2_q[rem];
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_parse_ics_info(struct aac_bs *bs, struct mpeg_aac_scratch *scratch, uint32_t ch, uint32_t sr_index)
{
    uint32_t reserved_bit = aac_bs_get1(bs);
    uint32_t win_seq = aac_bs_get(bs, 2u);
    uint32_t win_shape = aac_bs_get1(bs);
    uint32_t max_sfb;

    (void)reserved_bit;
    scratch->window_sequence[ch] = (uint8_t)win_seq;
    scratch->window_shape[ch] = (uint8_t)win_shape;

    if (win_seq == AAC_WIN_EIGHT_SHORT) {
        uint32_t grouping;
        uint32_t num_groups = 1u;
        uint32_t g_len = 1u;
        uint32_t w;

        max_sfb = aac_bs_get(bs, 4u);
        if (max_sfb > (uint32_t)aac_num_swb_short[sr_index]) {
            return -1;
        }
        grouping = aac_bs_get(bs, 7u);
        for (w = 0u; w < 7u; w++) {
            if (((grouping >> (6u - w)) & 1u) != 0u) {
                g_len++;
            } else {
                scratch->group_len[ch][num_groups - 1u] = (uint8_t)g_len;
                num_groups++;
                g_len = 1u;
            }
        }
        scratch->group_len[ch][num_groups - 1u] = (uint8_t)g_len;
        scratch->num_window_groups[ch] = (uint8_t)num_groups;
    } else {
        uint32_t pred_present;

        max_sfb = aac_bs_get(bs, 6u);
        if (max_sfb > (uint32_t)aac_num_swb_long[sr_index]) {
            return -1;
        }
        pred_present = aac_bs_get1(bs);
        if (pred_present != 0u) {
            /* Main profile prediction is forbidden in AAC-LC. */
            return -2;
        }
        scratch->num_window_groups[ch] = 1u;
        scratch->group_len[ch][0] = 1u;
    }

    scratch->max_sfb[ch] = (uint8_t)max_sfb;
    return (bs->overread != 0u) ? -1 : 0;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_parse_section_data(struct aac_bs *bs, struct mpeg_aac_scratch *scratch, uint32_t ch)
{
    uint32_t is_short = (scratch->window_sequence[ch] == AAC_WIN_EIGHT_SHORT) ? 1u : 0u;
    uint32_t sect_bits = (is_short != 0u) ? 3u : 5u;
    uint32_t sect_esc = (1u << sect_bits) - 1u;
    uint32_t num_groups = (uint32_t)scratch->num_window_groups[ch];
    uint32_t max_sfb = (uint32_t)scratch->max_sfb[ch];
    uint32_t g;

    for (g = 0u; g < num_groups; g++) {
        uint32_t k = 0u;

        while (k < max_sfb) {
            uint32_t cb = aac_bs_get(bs, 4u);
            uint32_t sect_len = 0u;
            uint32_t incr;
            uint32_t sfb;

            if (cb == 12u || bs->overread != 0u) {
                return -1;
            }
            do {
                incr = aac_bs_get(bs, sect_bits);
                sect_len += incr;
                if (k + sect_len > max_sfb || bs->overread != 0u) {
                    return -1;
                }
            } while (incr == sect_esc);

            if (sect_len == 0u) {
                return -1;
            }
            for (sfb = k; sfb < k + sect_len; sfb++) {
                scratch->sect_cb[ch][g][sfb] = (uint8_t)cb;
            }
            k += sect_len;
        }
    }

    return 0;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_parse_scalefactors(struct aac_bs *bs, struct mpeg_aac_scratch *scratch, uint32_t ch, int32_t global_gain)
{
    const uint16_t *restrict sf_lut = aac_huff_lut + aac_huff_offsets[0];
    uint32_t num_groups = (uint32_t)scratch->num_window_groups[ch];
    uint32_t max_sfb = (uint32_t)scratch->max_sfb[ch];
    int32_t sf_dpcm = global_gain;
    int32_t is_pos = 0;
    int32_t noise_nrg = global_gain - 90;
    uint32_t noise_pcm_flag = 1u;
    uint32_t g;

    for (g = 0u; g < num_groups; g++) {
        uint32_t sfb;

        for (sfb = 0u; sfb < max_sfb; sfb++) {
            uint32_t cb = (uint32_t)scratch->sect_cb[ch][g][sfb];

            if (cb == AAC_HCB_ZERO) {
                scratch->sf[ch][g][sfb] = 0;
            } else if (cb == AAC_HCB_IS || cb == AAC_HCB_IS2) {
                int32_t dpcm = (int32_t)aac_huff_decode(bs, sf_lut, AAC_HUFF_SF_ROOT_BITS) - 60;
                is_pos += dpcm;
                scratch->sf[ch][g][sfb] = (int16_t)is_pos;
            } else if (cb == AAC_HCB_NOISE) {
                if (noise_pcm_flag != 0u) {
                    int32_t pcm = (int32_t)aac_bs_get(bs, 9u) - 256;
                    noise_pcm_flag = 0u;
                    noise_nrg += pcm;
                } else {
                    int32_t dpcm = (int32_t)aac_huff_decode(bs, sf_lut, AAC_HUFF_SF_ROOT_BITS) - 60;
                    noise_nrg += dpcm;
                }
                scratch->sf[ch][g][sfb] = (int16_t)noise_nrg;
            } else {
                int32_t dpcm = (int32_t)aac_huff_decode(bs, sf_lut, AAC_HUFF_SF_ROOT_BITS) - 60;
                sf_dpcm += dpcm;
                /* A valid global gain plus deltas stays in 0..255, but some borderline encoders overshoot
                 * slightly. Tolerate -100..355 (stored as-is, with no clamp) and reject anything beyond. */
                if (sf_dpcm < -100 || sf_dpcm > 355) {
                    return -1;
                }
                scratch->sf[ch][g][sfb] = (int16_t)sf_dpcm;
            }
            if (bs->overread != 0u) {
                return -1;
            }
        }
    }

    return 0;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_parse_pulse_data(struct aac_bs *bs, struct mpeg_aac_scratch *scratch, uint32_t ch, uint32_t sr_index)
{
    uint32_t num_pulse = aac_bs_get(bs, 2u) + 1u;
    uint32_t start_sfb = aac_bs_get(bs, 6u);
    uint32_t i;

    if (scratch->window_sequence[ch] == AAC_WIN_EIGHT_SHORT) {
        return -1;
    }
    if (start_sfb >= (uint32_t)aac_num_swb_long[sr_index]) {
        return -1;
    }

    scratch->pulse_present[ch] = 1u;
    scratch->pulse_num[ch] = (uint8_t)num_pulse;
    scratch->pulse_start_sfb[ch] = (uint8_t)start_sfb;
    for (i = 0u; i < num_pulse; i++) {
        scratch->pulse_offset[ch][i] = (uint8_t)aac_bs_get(bs, 5u);
        scratch->pulse_amp[ch][i] = (uint8_t)aac_bs_get(bs, 4u);
    }
    return (bs->overread != 0u) ? -1 : 0;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_parse_tns_data(struct aac_bs *bs, struct mpeg_aac_scratch *scratch, uint32_t ch)
{
    uint32_t is_short = (scratch->window_sequence[ch] == AAC_WIN_EIGHT_SHORT) ? 1u : 0u;
    uint32_t n_win = (is_short != 0u) ? 8u : 1u;
    uint32_t n_filt_bits = (is_short != 0u) ? 1u : 2u;
    uint32_t len_bits = (is_short != 0u) ? 4u : 6u;
    uint32_t order_bits = (is_short != 0u) ? 3u : 5u;
    uint32_t filt_slot = 0u;
    uint32_t w;

    for (w = 0u; w < n_win; w++) {
        uint32_t n_filt = aac_bs_get(bs, n_filt_bits);
        uint32_t coef_res = 0u;
        uint32_t f;

        scratch->tns_n_filt[ch][w] = (uint8_t)n_filt;
        if (n_filt == 0u) {
            continue;
        }
        coef_res = aac_bs_get1(bs);

        for (f = 0u; f < n_filt; f++) {
            uint32_t length = aac_bs_get(bs, len_bits);
            uint32_t order = aac_bs_get(bs, order_bits);
            struct mpeg_aac_tns_filter *tf = &scratch->tns_filt[ch][filt_slot];

            if (filt_slot >= MPEG_AAC_MAX_GROUPS) {
                return -1;
            }
            filt_slot++;
            tf->length = (uint8_t)length;
            tf->order = (uint8_t)order;
            tf->direction = 0u;

            if (order > MPEG_AAC_MAX_TNS_ORDER) {
                return -1;
            }
            if (order > 0u) {
                uint32_t direction = aac_bs_get1(bs);
                uint32_t compress = aac_bs_get1(bs);
                uint32_t coef_len = (coef_res + 3u) - compress;
                const float *coef_tab;
                float a[MPEG_AAC_MAX_TNS_ORDER + 1u];
                float b[MPEG_AAC_MAX_TNS_ORDER + 1u];
                uint32_t m;

                tf->direction = (uint8_t)direction;
                if (coef_res == 0u) {
                    coef_tab = (compress != 0u) ? aac_tns_coef_3_1 : aac_tns_coef_3_0;
                } else {
                    coef_tab = (compress != 0u) ? aac_tns_coef_4_1 : aac_tns_coef_4_0;
                }

                a[0] = 1.0f;
                b[0] = 1.0f;
                for (m = 1u; m <= order; m++) {
                    uint32_t raw = aac_bs_get(bs, coef_len);
                    float km = coef_tab[raw];
                    uint32_t i;

                    for (i = 1u; i < m; i++) {
                        b[i] = a[i] + km * a[m - i];
                    }
                    b[m] = km;
                    for (i = 1u; i <= m; i++) {
                        a[i] = b[i];
                    }
                }
                for (m = 0u; m < order; m++) {
                    tf->lpc[m] = a[m + 1u];
                }
            }
            if (bs->overread != 0u) {
                return -1;
            }
        }
    }

    return 0;
}

/**
 * Reads an escape: `N` ones, a zero, then `N + 4` bits, coding `2^(N+4)` plus them. A prefix past 8 ones isn't the
 * format's and returns `AAC_MAX_QUANT + 1`, which the caller's range check refuses.
 */
MPEG_NOINLINE(aac_read_escape)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static uint32_t aac_read_escape(struct aac_bs *bs)
{
    uint32_t n = 0u;

    while (n <= AAC_MAX_ESCAPE_PREFIX && aac_bs_get1(bs) != 0u) {
        n++;
    }
    if (n > AAC_MAX_ESCAPE_PREFIX) {
        return AAC_MAX_QUANT + 1u;
    }
    return (1u << (n + 4u)) + aac_bs_get(bs, n + 4u);
}

/**
 * Decodes one scalefactor band `[dst .. dst + width)` directly into dequantised floats
 * (used on the 99.9% fast path where `pulse_present == 0`). Uses an 8-bit Huffman root table,
 * branchless 32-bit `mpeg_load_be32` bit-cache refill, branchless sign-bit XOR, and inline
 * `mpeg_lmbd0` escape decoding (zero function calls per escape). Returns -1 when an escape's prefix is past 8 ones,
 * whose value is past the format's 8,191 (the band is decoded as if the prefix were 8, so `mpeg_pow43` stays in its
 * domain), else 0.
 */
MPEG_INTERRUPTIBLE(aac_decode_band_float)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_decode_band_float(struct aac_bs *bs, float *restrict dst, uint32_t width, uint32_t cb, float gain)
{
    const uint16_t *restrict lut = aac_huff_lut + aac_huff_offsets[cb];
    const uint8_t *const start_ptr = bs->ptr;
    const int32_t start_bits_left = bs->bits_left;
    const uint8_t *ptr = start_ptr;
    const uint8_t *const end = bs->end;
    uint32_t cache = bs->cache;
    int32_t bits_left = start_bits_left;
    uint32_t overlong_escape = 0u;
    uint32_t k;

/* Refills `cache` to 24..31 valid bits (when at least 4 bytes remain, single branchless LDNW). */
#define AAC_REFILL                                                                                                     \
    do {                                                                                                               \
        if (bits_left >= 0 && bits_left <= 23) {                                                                       \
            if ((size_t)(end - ptr) >= 4u) {                                                                           \
                uint32_t nb_ = (uint32_t)(31 - bits_left) >> 3u;                                                       \
                uint32_t add_ = nb_ << 3u;                                                                             \
                uint32_t mask_ = 0xffffffffu << (32u - add_);                                                          \
                cache |= (mpeg_load_be32(ptr) & mask_) >> (uint32_t)bits_left;                                         \
                ptr += nb_;                                                                                            \
                bits_left += (int32_t)add_;                                                                            \
            } else {                                                                                                   \
                while (bits_left <= 24 && ptr < end) {                                                                 \
                    cache |= (uint32_t)(*ptr++) << (uint32_t)(24 - bits_left);                                         \
                    bits_left += 8;                                                                                    \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)

#define AAC_HUFF_FAST(out_payload)                                                                                     \
    do {                                                                                                               \
        uint32_t e_;                                                                                                   \
        uint32_t s_;                                                                                                   \
        if (bits_left < 24) {                                                                                          \
            AAC_REFILL;                                                                                                \
        }                                                                                                              \
        e_ = (uint32_t)lut[cache >> (32u - AAC_HUFF_SPEC_ROOT_BITS)];                                                  \
        if ((e_ & 0x8000u) != 0u) {                                                                                    \
            uint32_t w_ = AAC_HUFF_SPEC_ROOT_BITS;                                                                     \
            uint32_t c_ = 0u;                                                                                          \
            do {                                                                                                       \
                cache <<= w_;                                                                                          \
                c_ += w_;                                                                                              \
                w_ = e_ & 7u;                                                                                          \
                e_ = (uint32_t)lut[((e_ >> 3u) & 0x0fffu) + (cache >> (32u - w_))];                                    \
            } while ((e_ & 0x8000u) != 0u);                                                                            \
            bits_left -= (int32_t)c_;                                                                                  \
        }                                                                                                              \
        s_ = (e_ >> 10u) & 0x1fu;                                                                                      \
        cache <<= s_;                                                                                                  \
        bits_left -= (int32_t)s_;                                                                                      \
        (out_payload) = e_ & 0x03ffu;                                                                                  \
    } while (0)

#define AAC_DECODE_ESC(v_out)                                                                                          \
    do {                                                                                                               \
        uint32_t n_;                                                                                                   \
        uint32_t eb_;                                                                                                  \
        if (bits_left < 24) {                                                                                          \
            AAC_REFILL;                                                                                                \
        }                                                                                                              \
        n_ = mpeg_lmbd0(cache);                                                                                        \
        if (n_ > AAC_MAX_ESCAPE_PREFIX) {                                                                              \
            overlong_escape = 1u;                                                                                      \
            n_ = AAC_MAX_ESCAPE_PREFIX;                                                                                \
        }                                                                                                              \
        cache <<= (n_ + 1u);                                                                                           \
        bits_left -= (int32_t)(n_ + 1u);                                                                               \
        eb_ = n_ + 4u;                                                                                                 \
        if (bits_left < (int32_t)eb_) {                                                                                \
            AAC_REFILL;                                                                                                \
        }                                                                                                              \
        (v_out) = (1u << eb_) + (cache >> (32u - eb_));                                                                \
        cache <<= eb_;                                                                                                 \
        bits_left -= (int32_t)eb_;                                                                                     \
    } while (0)

    if (cb <= 2u) {
        /* 4-tuple signed (-1, 0, +1), biased by +1 (2 bits each). */
        float tbl[4];
        tbl[0] = -gain;
        tbl[1] = 0.0f;
        tbl[2] = gain;
        tbl[3] = 0.0f;
        for (k = 0u; k < width; k += 4u) {
            uint32_t p;

            AAC_HUFF_FAST(p);
            dst[k + 0u] = tbl[(p >> 6u) & 3u];
            dst[k + 1u] = tbl[(p >> 4u) & 3u];
            dst[k + 2u] = tbl[(p >> 2u) & 3u];
            dst[k + 3u] = tbl[p & 3u];
        }
    } else if (cb <= 4u) {
        /* 4-tuple unsigned (0, 1, 2) + branchless sign bits for nonzero entries. */
        float mag[4];
        mag[0] = 0.0f;
        mag[1] = gain;
        mag[2] = mpeg_pow43_table[2] * gain;
        mag[3] = 0.0f;
        for (k = 0u; k < width; k += 4u) {
            uint32_t p;
            uint32_t v0, v1, v2, v3;
            uint32_t nz0, nz1, nz2, nz3;
            uint32_t s0, s1, s2, s3;

            AAC_HUFF_FAST(p);
            v0 = (p >> 6u) & 3u;
            v1 = (p >> 4u) & 3u;
            v2 = (p >> 2u) & 3u;
            v3 = p & 3u;

            nz0 = (v0 != 0u) ? 1u : 0u;
            s0 = (nz0 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz0;
            nz1 = (v1 != 0u) ? 1u : 0u;
            s1 = (nz1 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz1;
            nz2 = (v2 != 0u) ? 1u : 0u;
            s2 = (nz2 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz2;
            nz3 = (v3 != 0u) ? 1u : 0u;
            s3 = (nz3 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz3;
            bits_left -= (int32_t)(nz0 + nz1 + nz2 + nz3);

            dst[k + 0u] = mpeg_u32_to_f32(mpeg_f32_to_u32(mag[v0]) ^ s0);
            dst[k + 1u] = mpeg_u32_to_f32(mpeg_f32_to_u32(mag[v1]) ^ s1);
            dst[k + 2u] = mpeg_u32_to_f32(mpeg_f32_to_u32(mag[v2]) ^ s2);
            dst[k + 3u] = mpeg_u32_to_f32(mpeg_f32_to_u32(mag[v3]) ^ s3);
        }
    } else if (cb <= 6u) {
        /* 2-tuple signed (-4..+4), biased by +4 (4 bits each). */
        for (k = 0u; k < width; k += 2u) {
            uint32_t p;
            int32_t v0;
            int32_t v1;
            uint32_t a0;
            uint32_t a1;
            float m0;
            float m1;

            AAC_HUFF_FAST(p);
            v0 = (int32_t)((p >> 4u) & 0x0fu) - 4;
            v1 = (int32_t)(p & 0x0fu) - 4;
            a0 = (v0 < 0) ? (uint32_t)(-v0) : (uint32_t)v0;
            a1 = (v1 < 0) ? (uint32_t)(-v1) : (uint32_t)v1;
            m0 = mpeg_pow43_table[a0] * gain;
            m1 = mpeg_pow43_table[a1] * gain;

            dst[k + 0u] = (v0 < 0) ? -m0 : m0;
            dst[k + 1u] = (v1 < 0) ? -m1 : m1;
        }
    } else if (cb <= 10u) {
        /* 2-tuple unsigned (0..7 or 0..12) + branchless sign bits for nonzero entries. */
        for (k = 0u; k < width; k += 2u) {
            uint32_t p;
            uint32_t v0;
            uint32_t v1;
            uint32_t nz0;
            uint32_t nz1;
            uint32_t s0;
            uint32_t s1;
            float m0;
            float m1;

            AAC_HUFF_FAST(p);
            v0 = (p >> 4u) & 0x0fu;
            v1 = p & 0x0fu;
            nz0 = (v0 != 0u) ? 1u : 0u;
            s0 = (nz0 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz0;
            nz1 = (v1 != 0u) ? 1u : 0u;
            s1 = (nz1 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz1;
            bits_left -= (int32_t)(nz0 + nz1);

            m0 = mpeg_pow43_table[v0] * gain;
            m1 = mpeg_pow43_table[v1] * gain;
            dst[k + 0u] = mpeg_u32_to_f32(mpeg_f32_to_u32(m0) ^ s0);
            dst[k + 1u] = mpeg_u32_to_f32(mpeg_f32_to_u32(m1) ^ s1);
        }
    } else {
        /* HCB 11 (ESC): 2-tuple unsigned (0..16, 5 bits each), branchless signs + inline LMBD escape. */
        for (k = 0u; k < width; k += 2u) {
            uint32_t p;
            uint32_t v0;
            uint32_t v1;
            uint32_t nz0;
            uint32_t nz1;
            uint32_t s0;
            uint32_t s1;
            float m0;
            float m1;

            AAC_HUFF_FAST(p);
            v0 = (p >> 5u) & 0x1fu;
            v1 = p & 0x1fu;
            nz0 = (v0 != 0u) ? 1u : 0u;
            s0 = (nz0 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz0;
            nz1 = (v1 != 0u) ? 1u : 0u;
            s1 = (nz1 != 0u) ? (cache & 0x80000000u) : 0u;
            cache <<= nz1;
            bits_left -= (int32_t)(nz0 + nz1);

            if (v0 == 16u) {
                AAC_DECODE_ESC(v0);
                m0 = mpeg_pow43(v0) * gain;
            } else {
                m0 = mpeg_pow43_table[v0] * gain;
            }
            if (v1 == 16u) {
                AAC_DECODE_ESC(v1);
                m1 = mpeg_pow43(v1) * gain;
            } else {
                m1 = mpeg_pow43_table[v1] * gain;
            }

            dst[k + 0u] = mpeg_u32_to_f32(mpeg_f32_to_u32(m0) ^ s0);
            dst[k + 1u] = mpeg_u32_to_f32(mpeg_f32_to_u32(m1) ^ s1);
        }
    }

    if (bits_left < 0) {
        bs->overread = 1u;
        bs->bits_read = bs->total_bits;
        bs->bits_left = 0;
        bs->cache = 0u;
        bs->ptr = end;
    } else {
        int32_t consumed_bits = (int32_t)(ptr - start_ptr) * 8 + (start_bits_left - bits_left);
        bs->ptr = ptr;
        bs->cache = cache;
        bs->bits_left = bits_left;
        bs->bits_read += (uint32_t)consumed_bits;
    }

#undef AAC_DECODE_ESC
#undef AAC_HUFF_FAST
#undef AAC_REFILL

    return (overlong_escape != 0u) ? -1 : 0;
}

/**
 * Decodes one scalefactor band into signed integer quantised coefficients (used only when
 * `pulse_present == 1` on a long window so pulse amplitudes are added before `|x|^(4/3)`).
 */
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_decode_band_int(struct aac_bs *bs, int16_t *restrict dst, uint32_t width, uint32_t cb)
{
    const uint16_t *restrict lut = aac_huff_lut + aac_huff_offsets[cb];
    uint32_t k;

    if (cb <= 2u) {
        for (k = 0u; k < width; k += 4u) {
            uint32_t p = aac_huff_decode(bs, lut, AAC_HUFF_SPEC_ROOT_BITS);
            dst[k + 0u] = (int16_t)((int32_t)((p >> 6u) & 3u) - 1);
            dst[k + 1u] = (int16_t)((int32_t)((p >> 4u) & 3u) - 1);
            dst[k + 2u] = (int16_t)((int32_t)((p >> 2u) & 3u) - 1);
            dst[k + 3u] = (int16_t)((int32_t)(p & 3u) - 1);
        }
    } else if (cb <= 4u) {
        for (k = 0u; k < width; k += 4u) {
            uint32_t p = aac_huff_decode(bs, lut, AAC_HUFF_SPEC_ROOT_BITS);
            uint32_t q[4];
            uint32_t j;

            q[0] = (p >> 6u) & 3u;
            q[1] = (p >> 4u) & 3u;
            q[2] = (p >> 2u) & 3u;
            q[3] = p & 3u;
            for (j = 0u; j < 4u; j++) {
                int32_t v = (int32_t)q[j];
                if (v != 0 && aac_bs_get1(bs) != 0u) {
                    v = -v;
                }
                dst[k + j] = (int16_t)v;
            }
        }
    } else if (cb <= 6u) {
        for (k = 0u; k < width; k += 2u) {
            uint32_t p = aac_huff_decode(bs, lut, AAC_HUFF_SPEC_ROOT_BITS);
            dst[k + 0u] = (int16_t)((int32_t)((p >> 4u) & 0x0fu) - 4);
            dst[k + 1u] = (int16_t)((int32_t)(p & 0x0fu) - 4);
        }
    } else if (cb <= 10u) {
        for (k = 0u; k < width; k += 2u) {
            uint32_t p = aac_huff_decode(bs, lut, AAC_HUFF_SPEC_ROOT_BITS);
            int32_t v0 = (int32_t)((p >> 4u) & 0x0fu);
            int32_t v1 = (int32_t)(p & 0x0fu);

            if (v0 != 0 && aac_bs_get1(bs) != 0u) {
                v0 = -v0;
            }
            if (v1 != 0 && aac_bs_get1(bs) != 0u) {
                v1 = -v1;
            }
            dst[k + 0u] = (int16_t)v0;
            dst[k + 1u] = (int16_t)v1;
        }
    } else {
        for (k = 0u; k < width; k += 2u) {
            uint32_t p = aac_huff_decode(bs, lut, AAC_HUFF_SPEC_ROOT_BITS);
            uint32_t v0 = (p >> 5u) & 0x1fu;
            uint32_t v1 = p & 0x1fu;
            uint32_t s0 = (v0 != 0u) ? aac_bs_get1(bs) : 0u;
            uint32_t s1 = (v1 != 0u) ? aac_bs_get1(bs) : 0u;

            if (v0 == 16u) {
                v0 = aac_read_escape(bs);
            }
            if (v1 == 16u) {
                v1 = aac_read_escape(bs);
            }
            dst[k + 0u] = (int16_t)((s0 != 0u) ? -(int32_t)v0 : (int32_t)v0);
            dst[k + 1u] = (int16_t)((s1 != 0u) ? -(int32_t)v1 : (int32_t)v1);
        }
    }
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_parse_spectral_data(struct aac_bs *bs, struct mpeg_aac_scratch *scratch, uint32_t ch, uint32_t sr_index)
{
    uint32_t is_short = (scratch->window_sequence[ch] == AAC_WIN_EIGHT_SHORT) ? 1u : 0u;
    const uint16_t *swb = (is_short != 0u) ? aac_swb_short_offsets[aac_swb_short_map[sr_index]]
                                           : aac_swb_long_offsets[aac_swb_long_map[sr_index]];
    uint32_t num_groups = (uint32_t)scratch->num_window_groups[ch];
    uint32_t max_sfb = (uint32_t)scratch->max_sfb[ch];
    float *spec = scratch->spec[ch];

    memset(spec, 0, sizeof(scratch->spec[ch]));

    if (scratch->pulse_present[ch] != 0u) {
        int16_t *quant = scratch->transform.quant;
        uint32_t sfb;
        uint32_t k;
        uint32_t i;

        memset(quant, 0, MPEG_AAC_FRAME_SAMPLES * sizeof(int16_t));
        for (sfb = 0u; sfb < max_sfb; sfb++) {
            uint32_t cb = (uint32_t)scratch->sect_cb[ch][0][sfb];
            if (cb >= 1u && cb <= AAC_HCB_ESC) {
                uint32_t start = (uint32_t)swb[sfb];
                uint32_t width = (uint32_t)swb[sfb + 1u] - start;
                aac_decode_band_int(bs, quant + start, width, cb);
                if (bs->overread != 0u) {
                    return -1;
                }
            }
        }

        /* Apply pulses to integer quantised coefficients before inverse quantisation. */
        k = (uint32_t)swb[scratch->pulse_start_sfb[ch]];
        for (i = 0u; i < (uint32_t)scratch->pulse_num[ch]; i++) {
            int32_t amp = (int32_t)scratch->pulse_amp[ch][i];
            k += (uint32_t)scratch->pulse_offset[ch][i];
            if (k >= MPEG_AAC_FRAME_SAMPLES) {
                return -1;
            }
            if (quant[k] > 0) {
                quant[k] = (int16_t)(quant[k] + amp);
            } else {
                quant[k] = (int16_t)(quant[k] - amp);
            }
        }

        for (sfb = 0u; sfb < max_sfb; sfb++) {
            uint32_t cb = (uint32_t)scratch->sect_cb[ch][0][sfb];
            if (cb <= AAC_HCB_ESC) {
                float gain = aac_pow2_quarter((int32_t)scratch->sf[ch][0][sfb] - 100);
                uint32_t start = (uint32_t)swb[sfb];
                uint32_t end = (uint32_t)swb[sfb + 1u];

                for (k = start; k < end; k++) {
                    int32_t q = (int32_t)quant[k];
                    /* An overlong escape, or pulses that lift a magnitude past the format's largest. */
                    if (q > (int32_t)AAC_MAX_QUANT || q < -(int32_t)AAC_MAX_QUANT) {
                        return -1;
                    }
                    if (q > 0) {
                        spec[k] = mpeg_pow43((uint32_t)q) * gain;
                    } else if (q < 0) {
                        spec[k] = -mpeg_pow43((uint32_t)(-q)) * gain;
                    }
                }
            }
        }
    } else if (is_short == 0u) {
        uint32_t sfb;

        for (sfb = 0u; sfb < max_sfb; sfb++) {
            uint32_t cb = (uint32_t)scratch->sect_cb[ch][0][sfb];
            if (cb >= 1u && cb <= AAC_HCB_ESC) {
                uint32_t start = (uint32_t)swb[sfb];
                uint32_t width = (uint32_t)swb[sfb + 1u] - start;
                float gain = aac_pow2_quarter((int32_t)scratch->sf[ch][0][sfb] - 100);
                if (aac_decode_band_float(bs, spec + start, width, cb, gain) != 0 || bs->overread != 0u) {
                    return -1;
                }
            }
        }
    } else {
        uint32_t w_base = 0u;
        uint32_t g;

        for (g = 0u; g < num_groups; g++) {
            uint32_t g_len = (uint32_t)scratch->group_len[ch][g];
            uint32_t sfb;

            for (sfb = 0u; sfb < max_sfb; sfb++) {
                uint32_t cb = (uint32_t)scratch->sect_cb[ch][g][sfb];
                if (cb >= 1u && cb <= AAC_HCB_ESC) {
                    uint32_t start = (uint32_t)swb[sfb];
                    uint32_t width = (uint32_t)swb[sfb + 1u] - start;
                    float gain = aac_pow2_quarter((int32_t)scratch->sf[ch][g][sfb] - 100);
                    uint32_t w;

                    for (w = 0u; w < g_len; w++) {
                        if (aac_decode_band_float(bs, spec + (w_base + w) * 128u + start, width, cb, gain) != 0
                            || bs->overread != 0u) {
                            return -1;
                        }
                    }
                }
            }
            w_base += g_len;
        }
    }

    return 0;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static int aac_parse_ics(struct aac_bs *bs, struct mpeg_aac_scratch *scratch, uint32_t ch, uint32_t common_window,
                         uint32_t sr_index)
{
    int32_t global_gain = (int32_t)aac_bs_get(bs, 8u);
    int err;

    scratch->pulse_present[ch] = 0u;
    memset(scratch->tns_n_filt[ch], 0, sizeof(scratch->tns_n_filt[ch]));

    if (common_window == 0u) {
        err = aac_parse_ics_info(bs, scratch, ch, sr_index);
        if (err != 0) {
            return err;
        }
    }

    err = aac_parse_section_data(bs, scratch, ch);
    if (err != 0) {
        return err;
    }

    err = aac_parse_scalefactors(bs, scratch, ch, global_gain);
    if (err != 0) {
        return err;
    }

    if (aac_bs_get1(bs) != 0u) {
        err = aac_parse_pulse_data(bs, scratch, ch, sr_index);
        if (err != 0) {
            return err;
        }
    }

    if (aac_bs_get1(bs) != 0u) {
        err = aac_parse_tns_data(bs, scratch, ch);
        if (err != 0) {
            return err;
        }
    }

    if (aac_bs_get1(bs) != 0u) {
        /* Gain control (SSR profile) is forbidden in AAC-LC. */
        return -2;
    }

    return aac_parse_spectral_data(bs, scratch, ch, sr_index);
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_skip_pce(struct aac_bs *bs)
{
    uint32_t num_front;
    uint32_t num_side;
    uint32_t num_back;
    uint32_t num_lfe;
    uint32_t num_assoc;
    uint32_t num_cc;
    uint32_t comment_bytes;

    (void)aac_bs_get(bs, 10u); /* element_instance_tag(4) + object_type(2) + sr_index(4) */
    num_front = aac_bs_get(bs, 4u);
    num_side = aac_bs_get(bs, 4u);
    num_back = aac_bs_get(bs, 4u);
    num_lfe = aac_bs_get(bs, 2u);
    num_assoc = aac_bs_get(bs, 3u);
    num_cc = aac_bs_get(bs, 4u);

    if (aac_bs_get1(bs) != 0u) {
        (void)aac_bs_get(bs, 4u);
    }
    if (aac_bs_get1(bs) != 0u) {
        (void)aac_bs_get(bs, 4u);
    }
    if (aac_bs_get1(bs) != 0u) {
        (void)aac_bs_get(bs, 3u);
    }

    aac_bs_skip(bs, (num_front + num_side + num_back + num_cc) * 5u + (num_lfe + num_assoc) * 4u);
    aac_bs_align(bs);
    comment_bytes = aac_bs_get(bs, 8u);
    aac_bs_skip(bs, comment_bytes * 8u);
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_apply_ms(struct mpeg_aac_scratch *scratch, uint32_t sr_index)
{
    uint32_t is_short = (scratch->window_sequence[0] == AAC_WIN_EIGHT_SHORT) ? 1u : 0u;
    const uint16_t *swb = (is_short != 0u) ? aac_swb_short_offsets[aac_swb_short_map[sr_index]]
                                           : aac_swb_long_offsets[aac_swb_long_map[sr_index]];
    uint32_t num_groups = (uint32_t)scratch->num_window_groups[0];
    uint32_t max_sfb = (uint32_t)scratch->max_sfb[0];
    uint32_t all_ms = (scratch->ms_mask_present == 2u) ? 1u : 0u;
    uint32_t w_base = 0u;
    uint32_t g;

    for (g = 0u; g < num_groups; g++) {
        uint32_t g_len = (uint32_t)scratch->group_len[0][g];
        uint32_t sfb;

        for (sfb = 0u; sfb < max_sfb; sfb++) {
            uint32_t cb0 = (uint32_t)scratch->sect_cb[0][g][sfb];
            uint32_t cb1 = (uint32_t)scratch->sect_cb[1][g][sfb];

            if ((all_ms != 0u || scratch->ms_used[g][sfb] != 0u) && cb0 < AAC_HCB_NOISE && cb1 < AAC_HCB_NOISE) {
                uint32_t start = (uint32_t)swb[sfb];
                uint32_t width = (uint32_t)swb[sfb + 1u] - start;
                uint32_t w;

                for (w = 0u; w < g_len; w++) {
                    float *restrict l = scratch->spec[0] + (w_base + w) * 128u + start;
                    float *restrict r = scratch->spec[1] + (w_base + w) * 128u + start;
                    uint32_t k;

                    MPEG_MUST_ITERATE(4, 128, 4)
                    for (k = 0u; k < width; k++) {
                        float lv = l[k];
                        float rv = r[k];
                        l[k] = lv + rv;
                        r[k] = lv - rv;
                    }
                }
            }
        }
        w_base += g_len;
    }
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_fill_pns_band(float *restrict dst, uint32_t width, float scale, uint32_t *seed_io)
{
    uint32_t seed = *seed_io;
    float sum_sq = 0.0f;
    uint32_t k;

    for (k = 0u; k < width; k++) {
        int32_t r;
        float rf;

        seed = seed * 1664525u + 1013904223u;
        r = (int32_t)seed >> 16;
        rf = (float)r;
        dst[k] = rf;
        sum_sq += rf * rf;
    }
    *seed_io = seed;

    if (sum_sq > 0.0f) {
        float norm = scale * mpeg_rsqrtf(sum_sq);
        MPEG_MUST_ITERATE(4, 128, 4)
        for (k = 0u; k < width; k++) {
            dst[k] *= norm;
        }
    }
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_apply_pns(struct mpeg_aac_state *state, struct mpeg_aac_scratch *scratch, uint32_t channels,
                          uint32_t sr_index)
{
    uint32_t ch;

    for (ch = 0u; ch < channels; ch++) {
        uint32_t is_short = (scratch->window_sequence[ch] == AAC_WIN_EIGHT_SHORT) ? 1u : 0u;
        const uint16_t *swb = (is_short != 0u) ? aac_swb_short_offsets[aac_swb_short_map[sr_index]]
                                               : aac_swb_long_offsets[aac_swb_long_map[sr_index]];
        uint32_t num_groups = (uint32_t)scratch->num_window_groups[ch];
        uint32_t max_sfb = (uint32_t)scratch->max_sfb[ch];
        uint32_t w_base = 0u;
        uint32_t g;

        for (g = 0u; g < num_groups; g++) {
            uint32_t g_len = (uint32_t)scratch->group_len[ch][g];
            uint32_t sfb;

            for (sfb = 0u; sfb < max_sfb; sfb++) {
                if (scratch->sect_cb[ch][g][sfb] == AAC_HCB_NOISE) {
                    uint32_t start = (uint32_t)swb[sfb];
                    uint32_t width = (uint32_t)swb[sfb + 1u] - start;
                    float scale = aac_pow2_quarter((int32_t)scratch->sf[ch][g][sfb]);
                    uint32_t correlated = (ch == 1u && scratch->common_window != 0u && scratch->ms_mask_present != 0u
                                           && (scratch->ms_mask_present == 2u || scratch->ms_used[g][sfb] != 0u)
                                           && scratch->sect_cb[0][g][sfb] == AAC_HCB_NOISE)
                                              ? 1u
                                              : 0u;
                    uint32_t w;

                    if (correlated != 0u) {
                        float ratio =
                            aac_pow2_quarter((int32_t)scratch->sf[1][g][sfb] - (int32_t)scratch->sf[0][g][sfb]);
                        for (w = 0u; w < g_len; w++) {
                            const float *restrict src = scratch->spec[0] + (w_base + w) * 128u + start;
                            float *restrict dst = scratch->spec[1] + (w_base + w) * 128u + start;
                            uint32_t k;

                            MPEG_MUST_ITERATE(4, 128, 4)
                            for (k = 0u; k < width; k++) {
                                dst[k] = src[k] * ratio;
                            }
                        }
                    } else {
                        for (w = 0u; w < g_len; w++) {
                            aac_fill_pns_band(scratch->spec[ch] + (w_base + w) * 128u + start, width, scale,
                                              &state->pns_seed);
                        }
                    }
                }
            }
            w_base += g_len;
        }
    }
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_apply_is(struct mpeg_aac_scratch *scratch, uint32_t sr_index)
{
    uint32_t is_short = (scratch->window_sequence[0] == AAC_WIN_EIGHT_SHORT) ? 1u : 0u;
    const uint16_t *swb = (is_short != 0u) ? aac_swb_short_offsets[aac_swb_short_map[sr_index]]
                                           : aac_swb_long_offsets[aac_swb_long_map[sr_index]];
    uint32_t num_groups = (uint32_t)scratch->num_window_groups[0];
    uint32_t max_sfb = (uint32_t)scratch->max_sfb[0];
    uint32_t w_base = 0u;
    uint32_t g;

    for (g = 0u; g < num_groups; g++) {
        uint32_t g_len = (uint32_t)scratch->group_len[0][g];
        uint32_t sfb;

        for (sfb = 0u; sfb < max_sfb; sfb++) {
            uint32_t cb1 = (uint32_t)scratch->sect_cb[1][g][sfb];

            if (cb1 == AAC_HCB_IS || cb1 == AAC_HCB_IS2) {
                uint32_t start = (uint32_t)swb[sfb];
                uint32_t width = (uint32_t)swb[sfb + 1u] - start;
                float scale = aac_pow2_quarter(-(int32_t)scratch->sf[1][g][sfb]);
                int32_t invert = (cb1 == AAC_HCB_IS2) ? -1 : 1;
                uint32_t w;

                if (scratch->ms_mask_present == 1u && scratch->ms_used[g][sfb] != 0u) {
                    invert = -invert;
                }
                if (invert < 0) {
                    scale = -scale;
                }

                for (w = 0u; w < g_len; w++) {
                    const float *restrict src = scratch->spec[0] + (w_base + w) * 128u + start;
                    float *restrict dst = scratch->spec[1] + (w_base + w) * 128u + start;
                    uint32_t k;

                    MPEG_MUST_ITERATE(4, 128, 4)
                    for (k = 0u; k < width; k++) {
                        dst[k] = src[k] * scale;
                    }
                }
            }
        }
        w_base += g_len;
    }
}

/**
 * Register-resident Transposed Direct Form II all-pole TNS filter for `order <= 12` (100% of
 * ISO/IEC 14496-3 AAC-LC long/short filters). Breaks the Direct Form I dot-product dependency
 * chain to a single 8-cycle recurrence (`a0 * y_prev` + `SUBSP`) regardless of filter order.
 * `MPEG_DSP_LINKAGE` keeps it out-of-line and external on TI CGT so `restrict` on `spec` and `lpc`
 * survives the call site; on host compilers it stays `static`.
 */
MPEG_DSP_LINKAGE void mpeg_aac_tns_filter12(float *restrict spec, uint32_t size, int32_t inc, const float *restrict lpc, uint32_t order);

MPEG_NOINLINE(mpeg_aac_tns_filter12)
MPEG_INTERRUPTIBLE(mpeg_aac_tns_filter12)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_tns_filter12(float *restrict spec, uint32_t size, int32_t inc, const float *restrict lpc, uint32_t order)
{
    float a[12];
    float a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f;
    float y_prev = 0.0f;
    float *restrict p = spec;
    uint32_t j;
    uint32_t i;

    for (j = 0u; j < 12u; j++) {
        a[j] = (j < order) ? lpc[j] : 0.0f;
    }
    a0 = a[0];
    a1 = a[1];
    a2 = a[2];
    a3 = a[3];
    a4 = a[4];
    a5 = a[5];
    a6 = a[6];
    a7 = a[7];
    a8 = a[8];
    a9 = a[9];
    a10 = a[10];
    a11 = a[11];

    MPEG_MUST_ITERATE(1, 1024, 1)
    for (i = 0u; i < size; i++) {
        float t = *p - r0;
        float y = t - a0 * y_prev;

        *p = y;
        p += inc;
        r0 = r1 + a1 * y_prev;
        r1 = r2 + a2 * y_prev;
        r2 = r3 + a3 * y_prev;
        r3 = r4 + a4 * y_prev;
        r4 = r5 + a5 * y_prev;
        r5 = r6 + a6 * y_prev;
        r6 = r7 + a7 * y_prev;
        r7 = r8 + a8 * y_prev;
        r8 = r9 + a9 * y_prev;
        r9 = r10 + a10 * y_prev;
        r10 = a11 * y_prev;
        y_prev = y;
    }
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_apply_tns(struct mpeg_aac_scratch *scratch, uint32_t ch, uint32_t sr_index)
{
    uint32_t is_short = (scratch->window_sequence[ch] == AAC_WIN_EIGHT_SHORT) ? 1u : 0u;
    const uint16_t *swb = (is_short != 0u) ? aac_swb_short_offsets[aac_swb_short_map[sr_index]]
                                           : aac_swb_long_offsets[aac_swb_long_map[sr_index]];
    uint32_t num_swb = (is_short != 0u) ? (uint32_t)aac_num_swb_short[sr_index] : (uint32_t)aac_num_swb_long[sr_index];
    uint32_t tns_max_bands =
        (is_short != 0u) ? (uint32_t)aac_tns_max_bands_short[sr_index] : (uint32_t)aac_tns_max_bands_long[sr_index];
    uint32_t max_sfb = (uint32_t)scratch->max_sfb[ch];
    uint32_t limit_sfb = (max_sfb < tns_max_bands) ? max_sfb : tns_max_bands;
    uint32_t n_win = (is_short != 0u) ? 8u : 1u;
    uint32_t filt_slot = 0u;
    uint32_t w;

    for (w = 0u; w < n_win; w++) {
        uint32_t n_filt = (uint32_t)scratch->tns_n_filt[ch][w];
        uint32_t bottom = num_swb;
        float *spec = scratch->spec[ch] + w * 128u;
        uint32_t f;

        for (f = 0u; f < n_filt; f++) {
            const struct mpeg_aac_tns_filter *tf = &scratch->tns_filt[ch][filt_slot++];
            uint32_t top = bottom;
            uint32_t order = (uint32_t)tf->order;
            uint32_t top_clamped;
            uint32_t bot_clamped;
            uint32_t start_bin;
            uint32_t end_bin;
            uint32_t size;

            bottom = (top > (uint32_t)tf->length) ? (top - (uint32_t)tf->length) : 0u;
            if (order == 0u) {
                continue;
            }
            top_clamped = (top < limit_sfb) ? top : limit_sfb;
            bot_clamped = (bottom < limit_sfb) ? bottom : limit_sfb;
            if (top_clamped <= bot_clamped) {
                continue;
            }
            start_bin = (uint32_t)swb[bot_clamped];
            end_bin = (uint32_t)swb[top_clamped];
            size = end_bin - start_bin;
            if (size == 0u) {
                continue;
            }

            {
                int32_t inc = (tf->direction != 0u) ? -1 : 1;
                int32_t pos = (tf->direction != 0u) ? (int32_t)(end_bin - 1u) : (int32_t)start_bin;
                const float *lpc = tf->lpc;

                if (order <= 12u) {
                    mpeg_aac_tns_filter12(spec + pos, size, inc, lpc, order);
                } else {
                    uint32_t i;

                    for (i = 0u; i < size; i++) {
                        float acc = spec[pos];
                        uint32_t lim = (i < order) ? i : order;
                        uint32_t j;

                        for (j = 0u; j < lim; j++) {
                            acc -= lpc[j] * spec[pos - (int32_t)(j + 1u) * inc];
                        }
                        spec[pos] = acc;
                        pos += inc;
                    }
                }
            }
        }
    }
}

/*
 * C674x SPLOOP DIF radix-4/radix-2 complex FFT and fused IMDCT-2048 / IMDCT-256 helpers.
 *
 * These use `MPEG_DSP_LINKAGE` (external on TI CGT, `static` elsewhere): TI CGT's file-level alias
 * analysis otherwise looks through call sites that slice one buffer into four quarters and drops
 * `restrict`, inflating the SPLOOP initiation interval (`ii`) from 6-7 cycles to 24-30 cycles.
 */

MPEG_DSP_LINKAGE void mpeg_aac_fft_r4_along(float *restrict q0, float *restrict q1, float *restrict q2, float *restrict q3,
                           const float (*restrict tw)[2], uint32_t quarter, uint32_t tw_stride);
MPEG_DSP_LINKAGE void mpeg_aac_fft_r4_across(float *restrict q0, float *restrict q1, float *restrict q2, float *restrict q3,
                            const float *restrict shared, uint32_t blocks, uint32_t stride_floats);
MPEG_DSP_LINKAGE void mpeg_aac_fft_r4_unit(float *restrict q0, float *restrict q1, float *restrict q2, float *restrict q3,
                          uint32_t blocks, uint32_t stride_floats);
MPEG_DSP_LINKAGE void mpeg_aac_fft_r2_256(float *restrict data);
MPEG_DSP_LINKAGE void mpeg_aac_imdct_long_only(const float *restrict z, const float *restrict w_prev_lo, const float *restrict w_prev_hi,
                              const float *restrict w_cur_lo, const float *restrict w_cur_hi, float *restrict out_lo,
                              float *restrict out_hi, float *restrict ovl_lo, float *restrict ovl_hi);
MPEG_DSP_LINKAGE void mpeg_aac_imdct_long(const float *restrict spec, float *restrict fft_buf, float *restrict out, float *restrict ovl,
                         uint32_t win_seq, uint32_t prev_shape, uint32_t cur_shape);
MPEG_DSP_LINKAGE void mpeg_aac_imdct_short_add_quad(const float *restrict fft_buf, const float *restrict wl, const float *restrict wr,
                                   float *restrict d0, float *restrict d1, float *restrict d2, float *restrict d3);
MPEG_DSP_LINKAGE void mpeg_aac_imdct_short(const float *restrict spec, float *restrict fft_buf, float *restrict out, float *restrict ovl,
                          uint32_t prev_shape, uint32_t cur_shape);

/**
 * Radix-4 DIF butterfly stage along one block (`quarter = 128, 32, or 16`), producing binary
 * bit-reversed quarter order `(Y0, Y2, Y1, Y3)` with aligned `LDDW`/`STDW` float-pair access.
 */
MPEG_INTERRUPTIBLE(mpeg_aac_fft_r4_along)
MPEG_NOINLINE(mpeg_aac_fft_r4_along)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_fft_r4_along(float *restrict q0, float *restrict q1, float *restrict q2, float *restrict q3,
                           const float (*restrict tw)[2], uint32_t quarter, uint32_t tw_stride)
{
    int k;
    int q = (int)quarter;
    int ts = (int)tw_stride;

    MPEG_NASSERT(((uintptr_t)q0 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q1 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q2 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q3 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)tw & 7u) == 0u);
    MPEG_NASSERT(ts >= 1);

    MPEG_MUST_ITERATE(16, 128, 16)
    for (k = 0; k < q; k++) {
        int idx = k * ts;
        mpeg_f2_t a0 = mpeg_f2_load(q0 + 2 * k);
        mpeg_f2_t a1 = mpeg_f2_load(q1 + 2 * k);
        mpeg_f2_t a2 = mpeg_f2_load(q2 + 2 * k);
        mpeg_f2_t a3 = mpeg_f2_load(q3 + 2 * k);
        mpeg_f2_t w1 = mpeg_f2_load(tw[idx]);
        mpeg_f2_t w2 = mpeg_f2_load(tw[2 * idx]);
        mpeg_f2_t w3 = mpeg_f2_load(tw[3 * idx]);

        float x0r = mpeg_f2_lo(a0);
        float x0i = mpeg_f2_hi(a0);
        float x1r = mpeg_f2_lo(a1);
        float x1i = mpeg_f2_hi(a1);
        float x2r = mpeg_f2_lo(a2);
        float x2i = mpeg_f2_hi(a2);
        float x3r = mpeg_f2_lo(a3);
        float x3i = mpeg_f2_hi(a3);

        float t0r = x0r + x2r;
        float t0i = x0i + x2i;
        float t1r = x0r - x2r;
        float t1i = x0i - x2i;
        float t2r = x1r + x3r;
        float t2i = x1i + x3i;
        float t3r = x1r - x3r;
        float t3i = x1i - x3i;

        float y2r = t0r - t2r;
        float y2i = t0i - t2i;
        float y1r = t1r + t3i;
        float y1i = t1i - t3r;
        float y3r = t1r - t3i;
        float y3i = t1i + t3r;

        float w1r = mpeg_f2_lo(w1);
        float w1i = mpeg_f2_hi(w1);
        float w2r = mpeg_f2_lo(w2);
        float w2i = mpeg_f2_hi(w2);
        float w3r = mpeg_f2_lo(w3);
        float w3i = mpeg_f2_hi(w3);

        mpeg_f2_store(q0 + 2 * k, t0r + t2r, t0i + t2i);
        mpeg_f2_store(q1 + 2 * k, y2r * w2r - y2i * w2i, y2r * w2i + y2i * w2r);
        mpeg_f2_store(q2 + 2 * k, y1r * w1r - y1i * w1i, y1r * w1i + y1i * w1r);
        mpeg_f2_store(q3 + 2 * k, y3r * w3r - y3i * w3i, y3r * w3i + y3i * w3r);
    }
}

/**
 * Radix-4 DIF butterfly stage across `blocks` blocks sharing one fixed twiddle triple `(w1, w2, w3)`.
 * Non-inlined so TI CGT preserves `restrict` across all four quarters (`SPLOOPD 6`).
 */
MPEG_INTERRUPTIBLE(mpeg_aac_fft_r4_across)
MPEG_NOINLINE(mpeg_aac_fft_r4_across)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_fft_r4_across(float *restrict q0, float *restrict q1, float *restrict q2, float *restrict q3,
                            const float *restrict shared, uint32_t blocks, uint32_t stride_floats)
{
    float w1r = shared[0];
    float w1i = shared[1];
    float w2r = shared[2];
    float w2i = shared[3];
    float w3r = shared[4];
    float w3i = shared[5];
    int b;
    int n = (int)blocks;
    int step = (int)stride_floats;

    MPEG_NASSERT(((uintptr_t)q0 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q1 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q2 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q3 & 7u) == 0u);
    MPEG_NASSERT(step >= 8);
    MPEG_NASSERT((step & 7) == 0);

    MPEG_MUST_ITERATE(4, 64, 4)
    for (b = 0; b < n; b++) {
        int off = b * step;
        mpeg_f2_t a0 = mpeg_f2_load(q0 + off);
        mpeg_f2_t a1 = mpeg_f2_load(q1 + off);
        mpeg_f2_t a2 = mpeg_f2_load(q2 + off);
        mpeg_f2_t a3 = mpeg_f2_load(q3 + off);

        float x0r = mpeg_f2_lo(a0);
        float x0i = mpeg_f2_hi(a0);
        float x1r = mpeg_f2_lo(a1);
        float x1i = mpeg_f2_hi(a1);
        float x2r = mpeg_f2_lo(a2);
        float x2i = mpeg_f2_hi(a2);
        float x3r = mpeg_f2_lo(a3);
        float x3i = mpeg_f2_hi(a3);

        float t0r = x0r + x2r;
        float t0i = x0i + x2i;
        float t1r = x0r - x2r;
        float t1i = x0i - x2i;
        float t2r = x1r + x3r;
        float t2i = x1i + x3i;
        float t3r = x1r - x3r;
        float t3i = x1i - x3i;

        float y2r = t0r - t2r;
        float y2i = t0i - t2i;
        float y1r = t1r + t3i;
        float y1i = t1i - t3r;
        float y3r = t1r - t3i;
        float y3i = t1i + t3r;

        mpeg_f2_store(q0 + off, t0r + t2r, t0i + t2i);
        mpeg_f2_store(q1 + off, y2r * w2r - y2i * w2i, y2r * w2i + y2i * w2r);
        mpeg_f2_store(q2 + off, y1r * w1r - y1i * w1i, y1r * w1i + y1i * w1r);
        mpeg_f2_store(q3 + off, y3r * w3r - y3i * w3i, y3r * w3i + y3i * w3r);
    }
}

/** Unit-twiddle radix-4 butterfly across `blocks` blocks (zero multiplies). */
MPEG_INTERRUPTIBLE(mpeg_aac_fft_r4_unit)
MPEG_NOINLINE(mpeg_aac_fft_r4_unit)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_fft_r4_unit(float *restrict q0, float *restrict q1, float *restrict q2, float *restrict q3,
                          uint32_t blocks, uint32_t stride_floats)
{
    int b;
    int n = (int)blocks;
    int step = (int)stride_floats;

    MPEG_NASSERT(((uintptr_t)q0 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q1 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q2 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)q3 & 7u) == 0u);
    MPEG_NASSERT(step >= 8);
    MPEG_NASSERT((step & 7) == 0);

    MPEG_MUST_ITERATE(4, 64, 4)
    for (b = 0; b < n; b++) {
        int off = b * step;
        mpeg_f2_t a0 = mpeg_f2_load(q0 + off);
        mpeg_f2_t a1 = mpeg_f2_load(q1 + off);
        mpeg_f2_t a2 = mpeg_f2_load(q2 + off);
        mpeg_f2_t a3 = mpeg_f2_load(q3 + off);

        float x0r = mpeg_f2_lo(a0);
        float x0i = mpeg_f2_hi(a0);
        float x1r = mpeg_f2_lo(a1);
        float x1i = mpeg_f2_hi(a1);
        float x2r = mpeg_f2_lo(a2);
        float x2i = mpeg_f2_hi(a2);
        float x3r = mpeg_f2_lo(a3);
        float x3i = mpeg_f2_hi(a3);

        float t0r = x0r + x2r;
        float t0i = x0i + x2i;
        float t1r = x0r - x2r;
        float t1i = x0i - x2i;
        float t2r = x1r + x3r;
        float t2i = x1i + x3i;
        float t3r = x1r - x3r;
        float t3i = x1i - x3i;

        mpeg_f2_store(q0 + off, t0r + t2r, t0i + t2i);
        mpeg_f2_store(q1 + off, t0r - t2r, t0i - t2i);
        mpeg_f2_store(q2 + off, t1r + t3i, t1i - t3r);
        mpeg_f2_store(q3 + off, t1r - t3i, t1i + t3r);
    }
}

/** Final radix-2 butterfly stage for the 512-pt DIF FFT (`256` adjacent pairs). */
MPEG_INTERRUPTIBLE(mpeg_aac_fft_r2_256)
MPEG_NOINLINE(mpeg_aac_fft_r2_256)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_fft_r2_256(float *restrict data)
{
    uint32_t p;

    MPEG_NASSERT(((uintptr_t)data & 7u) == 0u);
    MPEG_UNROLL(1)
    MPEG_MUST_ITERATE(256, 256, 256)
    for (p = 0u; p < 256u; p++) {
        mpeg_f2_t a0 = mpeg_f2_load(data + 4u * p);
        mpeg_f2_t a1 = mpeg_f2_load(data + 4u * p + 2u);
        float x0r = mpeg_f2_lo(a0);
        float x0i = mpeg_f2_hi(a0);
        float x1r = mpeg_f2_lo(a1);
        float x1i = mpeg_f2_hi(a1);

        mpeg_f2_store(data + 4u * p, x0r + x1r, x0i + x1i);
        mpeg_f2_store(data + 4u * p + 2u, x0r - x1r, x0i - x1i);
    }
}

/** 512-point in-place DIF radix-4/2 complex FFT (`4^4 x 2`), output in 9-bit reversed order. */
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_fft512_dif(float *restrict data)
{
    uint32_t b;
    uint32_t k;

    /* Stage 0: 1 block, quarter = 128, tw_stride = 1. */
    mpeg_aac_fft_r4_along(data, data + 256u, data + 512u, data + 768u, aac_fft512_tw, 128u, 1u);

    /* Stage 1: 4 blocks, quarter = 32, tw_stride = 4. */
    for (b = 0u; b < 4u; b++) {
        float *base = data + b * 256u;
        mpeg_aac_fft_r4_along(base, base + 64u, base + 128u, base + 192u, aac_fft512_tw, 32u, 4u);
    }

    /* Stage 2: 16 blocks, quarter = 8, tw_stride = 16 -> across blocks. */
    mpeg_aac_fft_r4_unit(data, data + 16u, data + 32u, data + 48u, 16u, 64u);
    for (k = 1u; k < 8u; k++) {
        uint32_t idx = k * 16u;
        float shared[6];

        shared[0] = aac_fft512_tw[idx][0];
        shared[1] = aac_fft512_tw[idx][1];
        shared[2] = aac_fft512_tw[2u * idx][0];
        shared[3] = aac_fft512_tw[2u * idx][1];
        shared[4] = aac_fft512_tw[3u * idx][0];
        shared[5] = aac_fft512_tw[3u * idx][1];
        mpeg_aac_fft_r4_across(data + 2u * k, data + 16u + 2u * k, data + 32u + 2u * k, data + 48u + 2u * k, shared,
                               16u, 64u);
    }

    /* Stage 3: 64 blocks, quarter = 2, tw_stride = 64 -> across blocks. */
    mpeg_aac_fft_r4_unit(data, data + 4u, data + 8u, data + 12u, 64u, 16u);
    {
        float shared[6];
        shared[0] = aac_fft512_tw[64][0];
        shared[1] = aac_fft512_tw[64][1];
        shared[2] = aac_fft512_tw[128][0];
        shared[3] = aac_fft512_tw[128][1];
        shared[4] = aac_fft512_tw[192][0];
        shared[5] = aac_fft512_tw[192][1];
        mpeg_aac_fft_r4_across(data + 2u, data + 6u, data + 10u, data + 14u, shared, 64u, 16u);
    }

    /* Stage 4: 256 radix-2 pairs. */
    mpeg_aac_fft_r2_256(data);
}

/** 64-point in-place DIF radix-4 complex FFT (`4^3`), output in 6-bit reversed order. */
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static void aac_fft64_dif(float *restrict data)
{
    uint32_t k;

    /* Stage 0: 1 block, quarter = 16, tw_stride = 8. */
    mpeg_aac_fft_r4_along(data, data + 32u, data + 64u, data + 96u, aac_fft512_tw, 16u, 8u);

    /* Stage 1: 4 blocks, quarter = 4, tw_stride = 32 -> across blocks. */
    mpeg_aac_fft_r4_unit(data, data + 8u, data + 16u, data + 24u, 4u, 32u);
    for (k = 1u; k < 4u; k++) {
        uint32_t idx = k * 32u;
        float shared[6];

        shared[0] = aac_fft512_tw[idx][0];
        shared[1] = aac_fft512_tw[idx][1];
        shared[2] = aac_fft512_tw[2u * idx][0];
        shared[3] = aac_fft512_tw[2u * idx][1];
        shared[4] = aac_fft512_tw[3u * idx][0];
        shared[5] = aac_fft512_tw[3u * idx][1];
        mpeg_aac_fft_r4_across(data + 2u * k, data + 8u + 2u * k, data + 16u + 2u * k, data + 24u + 2u * k, shared, 4u,
                               32u);
    }

    /* Stage 2: 16 blocks, quarter = 1, unit twiddles. */
    mpeg_aac_fft_r4_unit(data, data + 2u, data + 4u, data + 6u, 16u, 8u);
}

/**
 * Disjoint-half post-twiddle + bit-reverse + window + overlap-add for `ONLY_LONG_SEQUENCE`.
 * Splitting lower/upper 512-sample halves into separate `restrict` parameters eliminates the
 * false loop-carried alias between `511 - 2*k` and `512 + 2*k`.
 */
MPEG_INTERRUPTIBLE(mpeg_aac_imdct_long_only)
MPEG_NOINLINE(mpeg_aac_imdct_long_only)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_imdct_long_only(const float *restrict z, const float *restrict w_prev_lo, const float *restrict w_prev_hi,
                              const float *restrict w_cur_lo, const float *restrict w_cur_hi, float *restrict out_lo,
                              float *restrict out_hi, float *restrict ovl_lo, float *restrict ovl_hi)
{
    int k;

    MPEG_NASSERT(((uintptr_t)z & 7u) == 0u);
    MPEG_MUST_ITERATE(256, 256, 256)
    for (k = 0; k < 256; k++) {
        uint32_t br = mpeg_bitr32((uint32_t)k) >> 23u;
        mpeg_f2_t zv = mpeg_f2_load(z + 2u * br);
        mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_long[k]);
        float zr = mpeg_f2_lo(zv);
        float zi = mpeg_f2_hi(zv);
        float wr = mpeg_f2_lo(tw);
        float wi = mpeg_f2_hi(tw);
        float r = zr * wr - zi * wi;
        float im = zr * wi + zi * wr;
        int ia = 511 - 2 * k;
        int ib = 2 * k;

        out_lo[ia] = ovl_lo[ia] - im * w_prev_lo[ia];
        out_hi[ib] = ovl_hi[ib] + im * w_prev_hi[ib];
        ovl_lo[ia] = -r * w_cur_hi[ib];
        ovl_hi[ib] = -r * w_cur_lo[ia];
    }

    MPEG_MUST_ITERATE(256, 256, 256)
    for (k = 0; k < 256; k++) {
        uint32_t m = 256u + (uint32_t)k;
        uint32_t br = mpeg_bitr32(m) >> 23u;
        mpeg_f2_t zv = mpeg_f2_load(z + 2u * br);
        mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_long[m]);
        float zr = mpeg_f2_lo(zv);
        float zi = mpeg_f2_hi(zv);
        float wr = mpeg_f2_lo(tw);
        float wi = mpeg_f2_hi(tw);
        float r = zr * wr - zi * wi;
        float im = zr * wi + zi * wr;
        int ia = 2 * k;
        int ib = 511 - 2 * k;

        out_lo[ia] = ovl_lo[ia] + r * w_prev_lo[ia];
        out_hi[ib] = ovl_hi[ib] - r * w_prev_hi[ib];
        ovl_lo[ia] = im * w_cur_hi[ib];
        ovl_hi[ib] = im * w_cur_lo[ia];
    }
}

/**
 * Fused long IMDCT-2048 + windowing + overlap-add directly into `out[0..1023]` and `ovl[0..1023]`.
 * External linkage keeps `restrict` on all four buffers across C674x SPLOOP scheduling.
 */
MPEG_INTERRUPTIBLE(mpeg_aac_imdct_long)
MPEG_NOINLINE(mpeg_aac_imdct_long)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_imdct_long(const float *restrict spec, float *restrict fft_buf, float *restrict out, float *restrict ovl,
                         uint32_t win_seq, uint32_t prev_shape, uint32_t cur_shape)
{
    const float *restrict w_prev_l = (prev_shape != 0u) ? aac_win_long_kbd : aac_win_long_sine;
    const float *restrict w_cur_l = (cur_shape != 0u) ? aac_win_long_kbd : aac_win_long_sine;
    const float *restrict w_prev_s = (prev_shape != 0u) ? aac_win_short_kbd : aac_win_short_sine;
    const float *restrict w_cur_s = (cur_shape != 0u) ? aac_win_short_kbd : aac_win_short_sine;
    uint32_t k;

    /* 1. Pre-twiddle: z[k] = (X[2k] + j*X[1023 - 2k]) * tw_long[k]. */
    MPEG_NASSERT(((uintptr_t)fft_buf & 7u) == 0u);
    MPEG_MUST_ITERATE(512, 512, 512)
    for (k = 0u; k < 512u; k++) {
        float u = spec[2u * k];
        float v = spec[1023u - 2u * k];
        mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_long[k]);
        float wr = mpeg_f2_lo(tw);
        float wi = mpeg_f2_hi(tw);

        mpeg_f2_store(fft_buf + 2u * k, u * wr - v * wi, u * wi + v * wr);
    }

    /* 2. 512-point DIF radix-4/2 complex FFT (output in 9-bit reversed order). */
    aac_fft512_dif(fft_buf);

    /* 3. Fused bit-reverse + post-twiddle + windowing + overlap-add. */
    if (win_seq == AAC_WIN_ONLY_LONG) {
        mpeg_aac_imdct_long_only(fft_buf, w_prev_l, w_prev_l + 512u, w_cur_l, w_cur_l + 512u, out, out + 512u, ovl,
                                 ovl + 512u);
    } else if (win_seq == AAC_WIN_LONG_START) {
        /* Left half uses full `w_prev_l`; right half is 1.0 [0..447], `w_cur_s` [448..575], 0.0 [576..1023]. */
        for (k = 0u; k < 256u; k++) {
            uint32_t br = mpeg_bitr32(k) >> 23u;
            mpeg_f2_t zv = mpeg_f2_load(fft_buf + 2u * br);
            mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_long[k]);
            float r = mpeg_f2_lo(zv) * mpeg_f2_lo(tw) - mpeg_f2_hi(zv) * mpeg_f2_hi(tw);
            float im = mpeg_f2_lo(zv) * mpeg_f2_hi(tw) + mpeg_f2_hi(zv) * mpeg_f2_lo(tw);
            uint32_t idx_a = 511u - 2u * k;
            uint32_t idx_b = 512u + 2u * k;

            out[idx_a] = ovl[idx_a] - im * w_prev_l[idx_a];
            out[idx_b] = ovl[idx_b] + im * w_prev_l[idx_b];
            if (idx_a < 448u) {
                ovl[idx_a] = -r;
            } else {
                ovl[idx_a] = -r * w_cur_s[575u - idx_a];
            }
            if (idx_b < 576u) {
                ovl[idx_b] = -r * w_cur_s[575u - idx_b];
            } else {
                ovl[idx_b] = 0.0f;
            }
        }

        for (k = 0u; k < 256u; k++) {
            uint32_t m = 256u + k;
            uint32_t br = mpeg_bitr32(m) >> 23u;
            mpeg_f2_t zv = mpeg_f2_load(fft_buf + 2u * br);
            mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_long[m]);
            float r = mpeg_f2_lo(zv) * mpeg_f2_lo(tw) - mpeg_f2_hi(zv) * mpeg_f2_hi(tw);
            float im = mpeg_f2_lo(zv) * mpeg_f2_hi(tw) + mpeg_f2_hi(zv) * mpeg_f2_lo(tw);
            uint32_t idx_a = 2u * k;
            uint32_t idx_b = 1023u - 2u * k;

            out[idx_a] = ovl[idx_a] + r * w_prev_l[idx_a];
            out[idx_b] = ovl[idx_b] - r * w_prev_l[idx_b];
            if (idx_a < 448u) {
                ovl[idx_a] = im;
            } else {
                ovl[idx_a] = im * w_cur_s[575u - idx_a];
            }
            if (idx_b < 576u) {
                ovl[idx_b] = im * w_cur_s[575u - idx_b];
            } else {
                ovl[idx_b] = 0.0f;
            }
        }
    } else {
        /* AAC_WIN_LONG_STOP: left half is 0.0 [0..447], `w_prev_s` [448..575], 1.0 [576..1023]; right uses `w_cur_l`. */
        for (k = 0u; k < 256u; k++) {
            uint32_t br = mpeg_bitr32(k) >> 23u;
            mpeg_f2_t zv = mpeg_f2_load(fft_buf + 2u * br);
            mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_long[k]);
            float r = mpeg_f2_lo(zv) * mpeg_f2_lo(tw) - mpeg_f2_hi(zv) * mpeg_f2_hi(tw);
            float im = mpeg_f2_lo(zv) * mpeg_f2_hi(tw) + mpeg_f2_hi(zv) * mpeg_f2_lo(tw);
            uint32_t idx_a = 511u - 2u * k;
            uint32_t idx_b = 512u + 2u * k;

            if (idx_a < 448u) {
                out[idx_a] = ovl[idx_a];
            } else {
                out[idx_a] = ovl[idx_a] - im * w_prev_s[idx_a - 448u];
            }
            if (idx_b < 576u) {
                out[idx_b] = ovl[idx_b] + im * w_prev_s[idx_b - 448u];
            } else {
                out[idx_b] = ovl[idx_b] + im;
            }
            ovl[idx_a] = -r * w_cur_l[idx_b];
            ovl[idx_b] = -r * w_cur_l[idx_a];
        }

        for (k = 0u; k < 256u; k++) {
            uint32_t m = 256u + k;
            uint32_t br = mpeg_bitr32(m) >> 23u;
            mpeg_f2_t zv = mpeg_f2_load(fft_buf + 2u * br);
            mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_long[m]);
            float r = mpeg_f2_lo(zv) * mpeg_f2_lo(tw) - mpeg_f2_hi(zv) * mpeg_f2_hi(tw);
            float im = mpeg_f2_lo(zv) * mpeg_f2_hi(tw) + mpeg_f2_hi(zv) * mpeg_f2_lo(tw);
            uint32_t idx_a = 2u * k;
            uint32_t idx_b = 1023u - 2u * k;

            if (idx_a < 448u) {
                out[idx_a] = ovl[idx_a];
            } else {
                out[idx_a] = ovl[idx_a] + r * w_prev_s[idx_a - 448u];
            }
            if (idx_b < 576u) {
                out[idx_b] = ovl[idx_b] - r * w_prev_s[idx_b - 448u];
            } else {
                out[idx_b] = ovl[idx_b] - r;
            }
            ovl[idx_a] = im * w_cur_l[idx_b];
            ovl[idx_b] = im * w_cur_l[idx_a];
        }
    }
}

/**
 * Branchless post-twiddle + bit-reverse + window + overlap-add for one 256-sample short block
 * into four disjoint 64-float `restrict` quarters `(d0, d1, d2, d3)` so TI CGT hits `SPLOOPD`
 * with zero loop-carried dependency and zero `DINT`/`RINT`.
 */
MPEG_INTERRUPTIBLE(mpeg_aac_imdct_short_add_quad)
MPEG_NOINLINE(mpeg_aac_imdct_short_add_quad)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_imdct_short_add_quad(const float *restrict fft_buf, const float *restrict wl, const float *restrict wr,
                                   float *restrict d0, float *restrict d1, float *restrict d2, float *restrict d3)
{
    int k;

    MPEG_NASSERT(((uintptr_t)fft_buf & 7u) == 0u);
    MPEG_MUST_ITERATE(32, 32, 32)
    for (k = 0; k < 32; k++) {
        uint32_t br = mpeg_bitr32((uint32_t)k) >> 26u;
        mpeg_f2_t zv = mpeg_f2_load(fft_buf + 2u * br);
        mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_short[k]);
        float r = mpeg_f2_lo(zv) * mpeg_f2_lo(tw) - mpeg_f2_hi(zv) * mpeg_f2_hi(tw);
        float im = mpeg_f2_lo(zv) * mpeg_f2_hi(tw) + mpeg_f2_hi(zv) * mpeg_f2_lo(tw);
        int ia = 63 - 2 * k;
        int ib = 2 * k;

        d0[ia] += -im * wl[ia];
        d1[ib] += im * wl[64 + ib];
        d2[ia] += -r * wr[64 + ib];
        d3[ib] += -r * wr[ia];
    }

    MPEG_MUST_ITERATE(32, 32, 32)
    for (k = 0; k < 32; k++) {
        uint32_t m = 32u + (uint32_t)k;
        uint32_t br = mpeg_bitr32(m) >> 26u;
        mpeg_f2_t zv = mpeg_f2_load(fft_buf + 2u * br);
        mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_short[m]);
        float r = mpeg_f2_lo(zv) * mpeg_f2_lo(tw) - mpeg_f2_hi(zv) * mpeg_f2_hi(tw);
        float im = mpeg_f2_lo(zv) * mpeg_f2_hi(tw) + mpeg_f2_hi(zv) * mpeg_f2_lo(tw);
        int ia = 2 * k;
        int ib = 63 - 2 * k;

        d0[ia] += r * wl[ia];
        d1[ib] += -r * wl[64 + ib];
        d2[ia] += im * wr[64 + ib];
        d3[ib] += im * wr[ia];
    }
}

/**
 * Eight overlapped IMDCT-256 blocks (`EIGHT_SHORT_SEQUENCE`).
 * Uses `fft_buf[0..127]` for each 64-pt FFT, `fft_buf[128..383]` as a 256-sample staging block for
 * the two windows (`w = 3, 4`) straddling the frame boundary, and `fft_buf[448..1023]` for the
 * 576-sample new overlap tail.
 */
MPEG_INTERRUPTIBLE(mpeg_aac_imdct_short)
MPEG_NOINLINE(mpeg_aac_imdct_short)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_aac_imdct_short(const float *restrict spec, float *restrict fft_buf, float *restrict out, float *restrict ovl,
                          uint32_t prev_shape, uint32_t cur_shape)
{
    const float *restrict w_prev_s = (prev_shape != 0u) ? aac_win_short_kbd : aac_win_short_sine;
    const float *restrict w_cur_s = (cur_shape != 0u) ? aac_win_short_kbd : aac_win_short_sine;
    float *restrict tmp256 = fft_buf + 128u;
    float *restrict new_ovl = fft_buf + 448u; /* 576 floats: fft_buf[448..1023] */
    uint32_t w;

    memcpy(out, ovl, MPEG_AAC_FRAME_SAMPLES * sizeof(float));
    memset(new_ovl, 0, 576u * sizeof(float));

    for (w = 0u; w < 8u; w++) {
        const float *restrict x = spec + w * 128u;
        const float *restrict wl = (w == 0u) ? w_prev_s : w_cur_s;
        const float *restrict wr = w_cur_s;
        uint32_t base = 448u + w * 128u;
        uint32_t k;

        /* Pre-twiddle 64 complex points into fft_buf[0..127]. */
        MPEG_MUST_ITERATE(64, 64, 64)
        for (k = 0u; k < 64u; k++) {
            float u = x[2u * k];
            float v = x[127u - 2u * k];
            mpeg_f2_t tw = mpeg_f2_load(aac_imdct_tw_short[k]);
            float twr = mpeg_f2_lo(tw);
            float twi = mpeg_f2_hi(tw);

            mpeg_f2_store(fft_buf + 2u * k, u * twr - v * twi, u * twi + v * twr);
        }

        aac_fft64_dif(fft_buf);

        if (base + 256u <= 1024u) {
            float *d = out + base;
            mpeg_aac_imdct_short_add_quad(fft_buf, wl, wr, d, d + 64u, d + 128u, d + 192u);
        } else if (base >= 1024u) {
            float *d = new_ovl + (base - 1024u);
            mpeg_aac_imdct_short_add_quad(fft_buf, wl, wr, d, d + 64u, d + 128u, d + 192u);
        } else {
            uint32_t head = 1024u - base;
            uint32_t tail = 256u - head;

            memset(tmp256, 0, 256u * sizeof(float));
            mpeg_aac_imdct_short_add_quad(fft_buf, wl, wr, tmp256, tmp256 + 64u, tmp256 + 128u, tmp256 + 192u);
            MPEG_MUST_ITERATE(64, 192, 64)
            for (k = 0u; k < head; k++) {
                out[base + k] += tmp256[k];
            }
            MPEG_MUST_ITERATE(64, 192, 64)
            for (k = 0u; k < tail; k++) {
                new_ovl[k] += tmp256[head + k];
            }
        }
    }

    memcpy(ovl, new_ovl, 576u * sizeof(float));
    memset(ovl + 576u, 0, (MPEG_AAC_FRAME_SAMPLES - 576u) * sizeof(float));
}

MPEG_NOINLINE(aac_decode_raw_core)
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static uint32_t aac_decode_raw_core(struct mpeg_aac_state *state, struct mpeg_aac_scratch *scratch,
                                    const uint8_t *payload, uint32_t payload_bytes, uint32_t sr_index, float *out_l,
                                    float *out_r, uint32_t *out_channels)
{
    struct aac_bs bs;
    uint32_t channels = 0u;
    uint32_t ch;
    int err;

    if (sr_index >= 13u || payload_bytes == 0u || out_l == NULL) {
        return MPEG_AAC_STATUS_BAD_FRAME;
    }

    aac_bs_init(&bs, payload, payload_bytes);
    scratch->common_window = 0u;
    scratch->ms_mask_present = 0u;

    for (;;) {
        uint32_t id = aac_bs_get(&bs, 3u);

        if (bs.overread != 0u) {
            return MPEG_AAC_STATUS_BAD_FRAME;
        }
        if (id == AAC_ID_END) {
            aac_bs_align(&bs);
            break;
        } else if (id == AAC_ID_SCE) {
            if (channels != 0u) {
                return MPEG_AAC_STATUS_UNSUPPORTED;
            }
            (void)aac_bs_get(&bs, 4u); /* element_instance_tag */
            err = aac_parse_ics(&bs, scratch, 0u, 0u, sr_index);
            if (err == -2) {
                return MPEG_AAC_STATUS_UNSUPPORTED;
            }
            if (err != 0) {
                return MPEG_AAC_STATUS_BAD_FRAME;
            }
            channels = 1u;
        } else if (id == AAC_ID_CPE) {
            uint32_t common_win;

            if (channels != 0u) {
                return MPEG_AAC_STATUS_UNSUPPORTED;
            }
            (void)aac_bs_get(&bs, 4u); /* element_instance_tag */
            common_win = aac_bs_get1(&bs);
            scratch->common_window = (uint8_t)common_win;

            if (common_win != 0u) {
                uint32_t ms_mask;

                err = aac_parse_ics_info(&bs, scratch, 0u, sr_index);
                if (err == -2) {
                    return MPEG_AAC_STATUS_UNSUPPORTED;
                }
                if (err != 0) {
                    return MPEG_AAC_STATUS_BAD_FRAME;
                }
                /* Copy shared ICS info from ch 0 to ch 1. */
                scratch->window_sequence[1] = scratch->window_sequence[0];
                scratch->window_shape[1] = scratch->window_shape[0];
                scratch->max_sfb[1] = scratch->max_sfb[0];
                scratch->num_window_groups[1] = scratch->num_window_groups[0];
                memcpy(scratch->group_len[1], scratch->group_len[0], sizeof(scratch->group_len[0]));

                ms_mask = aac_bs_get(&bs, 2u);
                if (ms_mask == 3u) {
                    return MPEG_AAC_STATUS_BAD_FRAME;
                }
                scratch->ms_mask_present = (uint8_t)ms_mask;
                if (ms_mask == 1u) {
                    uint32_t g;
                    for (g = 0u; g < (uint32_t)scratch->num_window_groups[0]; g++) {
                        uint32_t sfb;
                        for (sfb = 0u; sfb < (uint32_t)scratch->max_sfb[0]; sfb++) {
                            scratch->ms_used[g][sfb] = (uint8_t)aac_bs_get1(&bs);
                        }
                    }
                }
            }

            err = aac_parse_ics(&bs, scratch, 0u, common_win, sr_index);
            if (err == -2) {
                return MPEG_AAC_STATUS_UNSUPPORTED;
            }
            if (err != 0) {
                return MPEG_AAC_STATUS_BAD_FRAME;
            }

            err = aac_parse_ics(&bs, scratch, 1u, common_win, sr_index);
            if (err == -2) {
                return MPEG_AAC_STATUS_UNSUPPORTED;
            }
            if (err != 0) {
                return MPEG_AAC_STATUS_BAD_FRAME;
            }
            channels = 2u;
        } else if (id == AAC_ID_DSE) {
            uint32_t align;
            uint32_t cnt;

            (void)aac_bs_get(&bs, 4u); /* element_instance_tag */
            align = aac_bs_get1(&bs);
            cnt = aac_bs_get(&bs, 8u);
            if (cnt == 255u) {
                cnt += aac_bs_get(&bs, 8u);
            }
            if (align != 0u) {
                aac_bs_align(&bs);
            }
            aac_bs_skip(&bs, cnt * 8u);
        } else if (id == AAC_ID_PCE) {
            aac_skip_pce(&bs);
        } else if (id == AAC_ID_FIL) {
            uint32_t cnt = aac_bs_get(&bs, 4u);
            if (cnt == 15u) {
                cnt = (cnt + aac_bs_get(&bs, 8u)) - 1u;
            }
            aac_bs_skip(&bs, cnt * 8u);
        } else {
            /* ID_CCE or ID_LFE: unsupported in stereo AAC-LC. */
            return MPEG_AAC_STATUS_UNSUPPORTED;
        }
    }

    if (channels == 0u || bs.overread != 0u) {
        return MPEG_AAC_STATUS_BAD_FRAME;
    }

    /* Stereo & perceptual tools in ISO/IEC 14496-3 order: M/S -> PNS -> IS -> TNS. */
    if (channels == 2u && scratch->common_window != 0u && scratch->ms_mask_present != 0u) {
        aac_apply_ms(scratch, sr_index);
    }
    aac_apply_pns(state, scratch, channels, sr_index);
    if (channels == 2u && scratch->common_window != 0u) {
        aac_apply_is(scratch, sr_index);
    }
    for (ch = 0u; ch < channels; ch++) {
        aac_apply_tns(scratch, ch, sr_index);
    }

    /* Filterbank: IMDCT + windowing + overlap-add per decoded channel. */
    for (ch = 0u; ch < channels; ch++) {
        float *out = (ch == 0u) ? out_l : ((out_r != NULL) ? out_r : scratch->out[1]);
        uint32_t win_seq = (uint32_t)scratch->window_sequence[ch];
        uint32_t cur_shape = (uint32_t)scratch->window_shape[ch];

        if (win_seq == AAC_WIN_EIGHT_SHORT) {
            mpeg_aac_imdct_short(scratch->spec[ch], scratch->transform.fft_buf, out, state->overlap[ch],
                                 (uint32_t)state->prev_window_shape[ch], cur_shape);
        } else {
            mpeg_aac_imdct_long(scratch->spec[ch], scratch->transform.fft_buf, out, state->overlap[ch], win_seq,
                                (uint32_t)state->prev_window_shape[ch], cur_shape);
        }
        state->prev_window_shape[ch] = (uint8_t)cur_shape;
    }

    if (channels == 1u && out_r != NULL) {
        memcpy(out_r, out_l, MPEG_AAC_FRAME_SAMPLES * sizeof(float));
    }

    *out_channels = channels;
    return MPEG_AAC_STATUS_OK;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static uint32_t aac_find_adts_frame(const uint8_t *buf, uint32_t bytes, uint32_t *out_offset, uint32_t *out_hdr_len,
                                    uint32_t *out_frame_len, uint32_t *out_sr_idx, uint32_t *out_profile,
                                    uint32_t *out_num_blocks)
{
    uint32_t pos = 0u;

    if (buf == NULL || bytes < 7u) {
        return MPEG_AAC_STATUS_NEED_DATA;
    }

    while (pos <= bytes - 7u) {
        const uint8_t *h = buf + pos;
        const uint32_t avail = bytes - pos;

        if (h[0] == 0xffu && (h[1] & 0xf6u) == 0xf0u) {
            uint32_t prot_absent = (uint32_t)(h[1] & 1u);
            uint32_t hdr_len = (prot_absent != 0u) ? 7u : 9u;
            uint32_t profile = (uint32_t)((h[2] >> 6u) & 3u);
            uint32_t sr_idx = (uint32_t)((h[2] >> 2u) & 0x0fu);
            uint32_t ch_cfg = (uint32_t)(((h[2] & 1u) << 2u) | ((h[3] >> 6u) & 3u));
            uint32_t frame_len =
                ((uint32_t)(h[3] & 3u) << 11u) | ((uint32_t)h[4] << 3u) | ((uint32_t)(h[5] >> 5u) & 7u);
            uint32_t num_blocks = (uint32_t)(h[6] & 3u);

            if (sr_idx < 13u && ch_cfg <= 2u && frame_len >= hdr_len && (pos == 0u || num_blocks == 0u)) {
                if (frame_len > avail) {
                    /* Potential truncated frame at end of stream; if scanning past garbage, keep looking. */
                    if (pos == 0u) {
                        return MPEG_AAC_STATUS_NEED_DATA;
                    }
                } else {
                    /* If we skipped garbage and bytes remain after this candidate, confirm next ADTS sync. */
                    if (pos == 0u || avail - frame_len < 2u
                        || (h[frame_len] == 0xffu && (h[frame_len + 1u] & 0xf6u) == 0xf0u)) {
                        *out_offset = pos;
                        *out_hdr_len = hdr_len;
                        *out_frame_len = frame_len;
                        *out_sr_idx = sr_idx;
                        *out_profile = profile;
                        *out_num_blocks = num_blocks;
                        return MPEG_AAC_STATUS_OK;
                    }
                }
            }
        }
        pos++;
    }

    return MPEG_AAC_STATUS_NEED_DATA;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
void mpeg_aac_init(struct mpeg_aac_state *state)
{
    memset(state, 0, sizeof(*state));
    state->pns_seed = 0x1f2e3d4cu;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
uint32_t mpeg_aac_decode_raw_planar(struct mpeg_aac_state *state, struct mpeg_aac_scratch *scratch,
                                    const uint8_t *payload, uint32_t payload_bytes, uint32_t sr_index, float *left,
                                    float *right, struct mpeg_aac_frame_info *info)
{
    struct mpeg_aac_frame_info local_info;
    uint32_t channels = 0u;
    uint32_t status;

    if (info == NULL) {
        info = &local_info;
    }
    memset(info, 0, sizeof(*info));
    if (payload == NULL && payload_bytes != 0u) {
        info->status = MPEG_AAC_STATUS_BAD_FRAME;
        return 0u;
    }
    status = aac_decode_raw_core(state, scratch, payload, payload_bytes, sr_index, left, right, &channels);
    info->frame_bytes = payload_bytes;
    info->frame_offset = 0u;
    info->status = status;

    if (status == MPEG_AAC_STATUS_OK) {
        info->samples_per_channel = MPEG_AAC_FRAME_SAMPLES;
        info->channels = channels;
        info->sample_rate_hz = aac_sample_rates[sr_index];
        return MPEG_AAC_FRAME_SAMPLES;
    }

    return 0u;
}

/**
 * Shared ADTS path: planar output into `left`/`right`, or interleaved PCM24 into `pcm_out` when it
 * is non-NULL (decoding through `scratch->out`). A NULL destination fails `aac_decode_raw_core`
 * with `MPEG_AAC_STATUS_BAD_FRAME` before any state is touched.
 */
MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
static uint32_t aac_decode_adts_common(struct mpeg_aac_state *state, struct mpeg_aac_scratch *scratch,
                                       const uint8_t *adts, uint32_t adts_bytes, float *left, float *right,
                                       uint8_t *pcm_out, struct mpeg_aac_frame_info *info)
{
    struct mpeg_aac_frame_info local_info;
    uint32_t offset = 0u;
    uint32_t hdr_len = 0u;
    uint32_t frame_len = 0u;
    uint32_t sr_idx = 0u;
    uint32_t profile = 0u;
    uint32_t num_blocks = 0u;
    uint32_t channels = 0u;
    uint32_t status;

    if (info == NULL) {
        info = &local_info;
    }
    memset(info, 0, sizeof(*info));
    if (aac_find_adts_frame(adts, adts_bytes, &offset, &hdr_len, &frame_len, &sr_idx, &profile, &num_blocks)
        != MPEG_AAC_STATUS_OK) {
        info->status = MPEG_AAC_STATUS_NEED_DATA;
        return 0u;
    }

    info->frame_offset = offset;
    info->frame_bytes = offset + frame_len;
    info->sample_rate_hz = aac_sample_rates[sr_idx];

    /* ADTS profile == 1 is AAC-LC (audioObjectType = profile + 1 = 2); single raw_data_block only. */
    if (profile != 1u || num_blocks != 0u) {
        info->status = MPEG_AAC_STATUS_UNSUPPORTED;
        return 0u;
    }

    if (pcm_out != NULL) {
        left = scratch->out[0];
        right = scratch->out[1];
    }
    status = aac_decode_raw_core(state, scratch, adts + offset + hdr_len, frame_len - hdr_len, sr_idx, left, right,
                                 &channels);
    info->status = status;
    if (status != MPEG_AAC_STATUS_OK) {
        return 0u;
    }

    if (pcm_out != NULL) {
        mpeg_pcm24_pack(pcm_out, left, right, MPEG_AAC_FRAME_SAMPLES);
    }
    info->samples_per_channel = MPEG_AAC_FRAME_SAMPLES;
    info->channels = channels;
    return MPEG_AAC_FRAME_SAMPLES;
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
uint32_t mpeg_aac_decode_adts_planar(struct mpeg_aac_state *state, struct mpeg_aac_scratch *scratch,
                                     const uint8_t *adts, uint32_t adts_bytes, float *left, float *right,
                                     struct mpeg_aac_frame_info *info)
{
    return aac_decode_adts_common(state, scratch, adts, adts_bytes, left, right, NULL, info);
}

MPEG_CODE_SECTION(MPEG_AAC_CODE_SECTION)
uint32_t mpeg_aac_decode_adts_pcm24(struct mpeg_aac_state *state, struct mpeg_aac_scratch *scratch, const uint8_t *adts,
                                    uint32_t adts_bytes, uint8_t *pcm_out, struct mpeg_aac_frame_info *info)
{
    return aac_decode_adts_common(state, scratch, adts, adts_bytes, NULL, NULL, pcm_out, info);
}
