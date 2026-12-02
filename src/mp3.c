/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Portable, zero-allocation C11 MPEG-1/2/2.5 Layer III (MP3) floating-point decoder.
 *
 * Derived from CC0 1.0 (public domain) `lieff/minimp3` (commit ea99364):
 * - Layer III only (portable scalar C11 with zero external dependencies)
 * - Zero heap allocation, zero mutable globals, zero runtime math/division library calls
 * - Hardened bitreader and Huffman bounds for malformed/truncated bitstreams
 * - Circular 16-row QMF ring buffer (eliminates 15.4 KB/frame of state copies and 8.4 KB scratch)
 * - Transposed pre-scaled ISO synthesis window for clean software pipelining / vectorisation
 * - Shared 257-entry `mpeg_pow43` LUT + exact reciprocal-table fallback
 * - `rzero` tracking and zero-subband IMDCT skipping
 * - Optional fused signed 24-bit little-endian stereo packing
 *   (configurable headroom via `MPEG_PCM24_HEADROOM_SHIFT`)
 */
#include "mp3.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "mp3_tables.h"
#include "mpeg_platform.h"
#include "mpeg_pow43.h"

#define MPEG_PCM24_CODE_SECTION MPEG_MP3_CODE_SECTION
#include "mpeg_pcm24.h"

#define MP3_HDR_SIZE 4u
#define MP3_MAX_SYNC_MATCHES 10u
#define MP3_SHORT_BLOCK_TYPE 2u
#define MP3_STOP_BLOCK_TYPE 3u

#define MP3_HDR_IS_MONO(h) (((h)[3] & 0xc0u) == 0xc0u)
#define MP3_HDR_IS_MS_STEREO(h) (((h)[3] & 0xe0u) == 0x60u)
#define MP3_HDR_IS_FREE_FORMAT(h) (((h)[2] & 0xf0u) == 0u)
#define MP3_HDR_IS_CRC(h) (((h)[1] & 1u) == 0u)
#define MP3_HDR_PADDING(h) (((h)[2] >> 1u) & 1u)
#define MP3_HDR_IS_MPEG1(h) (((h)[1] & 8u) != 0u)
#define MP3_HDR_NOT_MPEG25(h) (((h)[1] & 16u) != 0u)
#define MP3_HDR_IS_I_STEREO(h) (((h)[3] & 0x10u) != 0u)
#define MP3_HDR_IS_MS_BIT(h) (((h)[3] & 0x20u) != 0u)
#define MP3_HDR_LAYER_BITS(h) (((h)[1] >> 1u) & 3u)
#define MP3_HDR_BITRATE_IDX(h) ((uint32_t)((h)[2] >> 4u))
#define MP3_HDR_SR_IDX(h) ((uint32_t)(((h)[2] >> 2u) & 3u))
#define MP3_HDR_MY_SR(h) (MP3_HDR_SR_IDX(h) + ((((uint32_t)(h)[1] >> 3u) & 1u) + (((uint32_t)(h)[1] >> 4u) & 1u)) * 3u)

#define MP3_BITS_DEQUANTIZER_OUT (-1)
#define MP3_MAX_SCF (255 + MP3_BITS_DEQUANTIZER_OUT * 4 - 210)
#define MP3_MAX_SCFI ((MP3_MAX_SCF + 3) & ~3)

struct mp3_bs {
    const uint8_t *buf;
    uint32_t pos;
    uint32_t limit;
};

struct mp3_gr_info {
    const uint8_t *sfbtab;
    uint16_t part_23_length;
    uint16_t big_values;
    uint16_t scalefac_compress;
    uint8_t global_gain;
    uint8_t block_type;
    uint8_t mixed_block_flag;
    uint8_t n_long_sfb;
    uint8_t n_short_sfb;
    uint8_t table_select[3];
    uint8_t region_count[3];
    uint8_t subblock_gain[3];
    uint8_t preflag;
    uint8_t scalefac_scale;
    uint8_t count1_table;
    uint8_t scfsi;
};

/**
 * Exact base Layer III frame byte sizes without padding (`144 * bitrate / sr` for MPEG-1,
 * `72 * bitrate / sr` for MPEG-2, `72 * bitrate / sr` for MPEG-2.5), indexed by
 * `[version_group * 3 + sr_idx][bitrate_idx]` where version_group is:
 *   0 = MPEG-2.5 (11025, 12000, 8000 Hz)
 *   1 = MPEG-2   (22050, 24000, 16000 Hz)
 *   2 = MPEG-1   (44100, 48000, 32000 Hz)
 * Zero runtime integer divisions.
 */
MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
static const uint16_t mp3_frame_bytes_table[9][15] = {
    /* MPEG-2.5: 11025, 12000, 8000 Hz (bitrate: 0,8,16,24,32,40,48,56,64,80,96,112,128,144,160 kbps) */
    {0, 52, 104, 156, 208, 261, 313, 365, 417, 522, 626, 731, 835, 940, 1044},
    {0, 48, 96, 144, 192, 240, 288, 336, 384, 480, 576, 672, 768, 864, 960},
    {0, 72, 144, 216, 288, 360, 432, 504, 576, 720, 864, 1008, 1152, 1296, 1440},
    /* MPEG-2: 22050, 24000, 16000 Hz */
    {0, 26, 52, 78, 104, 130, 156, 182, 208, 261, 313, 365, 417, 470, 522},
    {0, 24, 48, 72, 96, 120, 144, 168, 192, 240, 288, 336, 384, 432, 480},
    {0, 36, 72, 108, 144, 180, 216, 252, 288, 360, 432, 504, 576, 648, 720},
    /* MPEG-1: 44100, 48000, 32000 Hz (bitrate: 0,32,40,48,56,64,80,96,112,128,160,192,224,256,320 kbps) */
    {0, 104, 130, 156, 182, 208, 261, 313, 365, 417, 522, 626, 731, 835, 1044},
    {0, 96, 120, 144, 168, 192, 240, 288, 336, 384, 480, 576, 672, 768, 960},
    {0, 144, 180, 216, 252, 288, 360, 432, 504, 576, 720, 864, 1008, 1152, 1440},
};

MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
static const uint16_t mp3_bitrate_kbps_table[2][15] = {
    {0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},
    {0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320},
};

MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
static const uint32_t mp3_sample_rate_table[9] = {
    11025u, 12000u, 8000u, 22050u, 24000u, 16000u, 44100u, 48000u, 32000u,
};

static inline uint32_t mp3_min_u32(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

static inline uint32_t mp3_max_u32(uint32_t a, uint32_t b)
{
    return a > b ? a : b;
}

static inline void mp3_bs_init(struct mp3_bs *bs, const uint8_t *data, uint32_t bytes)
{
    bs->buf = data;
    bs->pos = 0u;
    bs->limit = bytes * 8u;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static uint32_t mp3_get_bits(struct mp3_bs *bs, uint32_t n)
{
    uint32_t s;
    uint32_t pos = bs->pos;
    uint32_t next;
    uint32_t cache = 0u;
    int32_t shl;
    const uint8_t *p;

    if (n == 0u || pos > bs->limit || n > bs->limit - pos) {
        bs->pos = bs->limit + 1u;
        return 0u;
    }

    s = pos & 7u;
    shl = (int32_t)(n + s);
    p = bs->buf + (pos >> 3u);
    bs->pos = pos + n;

    next = (uint32_t)(*p++) & (255u >> s);
    while ((shl -= 8) > 0) {
        cache |= next << (uint32_t)shl;
        next = (uint32_t)(*p++);
    }
    return cache | (next >> (uint32_t)(-shl));
}

/** Accepts MPEG-1, MPEG-2, and MPEG-2.5 Layer III headers only. */
static inline int mp3_hdr_valid(const uint8_t *h)
{
    return h[0] == 0xffu && ((h[1] & 0xf0u) == 0xf0u || (h[1] & 0xfeu) == 0xe2u) && (MP3_HDR_LAYER_BITS(h) == 1u)
           && (MP3_HDR_BITRATE_IDX(h) != 15u) && (MP3_HDR_SR_IDX(h) != 3u);
}

static inline int mp3_hdr_compare(const uint8_t *h1, const uint8_t *h2)
{
    return mp3_hdr_valid(h2) && (((h1[1] ^ h2[1]) & 0xfeu) == 0u) && (((h1[2] ^ h2[2]) & 0x0cu) == 0u)
           && (MP3_HDR_IS_FREE_FORMAT(h1) == MP3_HDR_IS_FREE_FORMAT(h2));
}

static inline uint32_t mp3_hdr_ver_sr_row(const uint8_t *h)
{
    uint32_t ver_group = MP3_HDR_IS_MPEG1(h) ? 2u : (MP3_HDR_NOT_MPEG25(h) ? 1u : 0u);
    return ver_group * 3u + MP3_HDR_SR_IDX(h);
}

static inline uint32_t mp3_hdr_bitrate_kbps(const uint8_t *h)
{
    return (uint32_t)mp3_bitrate_kbps_table[MP3_HDR_IS_MPEG1(h) ? 1u : 0u][MP3_HDR_BITRATE_IDX(h)];
}

static inline uint32_t mp3_hdr_sample_rate_hz(const uint8_t *h)
{
    return mp3_sample_rate_table[mp3_hdr_ver_sr_row(h)];
}

static inline uint32_t mp3_hdr_frame_samples(const uint8_t *h)
{
    return MP3_HDR_IS_MPEG1(h) ? 1152u : 576u;
}

static inline uint32_t mp3_hdr_frame_bytes(const uint8_t *h, uint32_t free_format_size)
{
    uint32_t bytes = (uint32_t)mp3_frame_bytes_table[mp3_hdr_ver_sr_row(h)][MP3_HDR_BITRATE_IDX(h)];
    return bytes != 0u ? bytes : free_format_size;
}

/** Divides `val` (< 512) by `d` in `{1, 3, 4, 5, 6}` without RTS integer division. */
static inline uint32_t mp3_div_small(uint32_t val, uint32_t d, uint32_t *rem_out)
{
    uint32_t q;

    switch (d) {
    case 1u:
        q = val;
        break;
    case 3u:
        q = (val * 0xaaabu) >> 17u;
        break;
    case 4u:
        q = val >> 2u;
        break;
    case 5u:
        q = (val * 0xcccdu) >> 18u;
        break;
    default: /* 6 */
        q = (val * 0xaaabu) >> 18u;
        break;
    }
    *rem_out = val - q * d;
    return q;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static int32_t mp3_read_side_info(struct mp3_bs *bs, struct mp3_gr_info *gr, const uint8_t *hdr)
{
    uint32_t tables;
    uint32_t scfsi = 0u;
    uint32_t main_data_begin;
    uint32_t part_23_sum = 0u;
    uint32_t sr_idx = MP3_HDR_MY_SR(hdr);
    uint32_t gr_count = MP3_HDR_IS_MONO(hdr) ? 1u : 2u;
    int is_mpeg1 = MP3_HDR_IS_MPEG1(hdr);
    int is_mono = MP3_HDR_IS_MONO(hdr);

    sr_idx -= (sr_idx != 0u) ? 1u : 0u;

    if (is_mpeg1) {
        gr_count *= 2u;
        main_data_begin = mp3_get_bits(bs, 9u);
        scfsi = mp3_get_bits(bs, 7u + gr_count);
        /* Mask off private_bits above scfsi so granule 0 always gets scfsi == 0. */
        scfsi &= is_mono ? 0x0fu : 0xffu;
    } else {
        main_data_begin = mp3_get_bits(bs, 8u + gr_count) >> gr_count;
    }

    do {
        if (is_mono) {
            scfsi <<= 4u;
        }
        gr->part_23_length = (uint16_t)mp3_get_bits(bs, 12u);
        part_23_sum += (uint32_t)gr->part_23_length;
        gr->big_values = (uint16_t)mp3_get_bits(bs, 9u);
        if (gr->big_values > 288u) {
            return -1;
        }
        gr->global_gain = (uint8_t)mp3_get_bits(bs, 8u);
        gr->scalefac_compress = (uint16_t)mp3_get_bits(bs, is_mpeg1 ? 4u : 9u);
        gr->sfbtab = mp3_scf_long[sr_idx];
        gr->n_long_sfb = 22u;
        gr->n_short_sfb = 0u;

        if (mp3_get_bits(bs, 1u) != 0u) {
            gr->block_type = (uint8_t)mp3_get_bits(bs, 2u);
            if (gr->block_type == 0u) {
                return -1;
            }
            gr->mixed_block_flag = (uint8_t)mp3_get_bits(bs, 1u);
            gr->region_count[0] = 7u;
            gr->region_count[1] = 255u;
            gr->region_count[2] = 0u;
            if (gr->block_type == MP3_SHORT_BLOCK_TYPE) {
                scfsi &= 0x0f0fu;
                if (gr->mixed_block_flag == 0u) {
                    gr->region_count[0] = 8u;
                    gr->sfbtab = mp3_scf_short[sr_idx];
                    gr->n_long_sfb = 0u;
                    gr->n_short_sfb = 39u;
                } else {
                    gr->sfbtab = mp3_scf_mixed[sr_idx];
                    gr->n_long_sfb = is_mpeg1 ? 8u : 6u;
                    gr->n_short_sfb = 30u;
                }
            }
            tables = mp3_get_bits(bs, 10u) << 5u;
            gr->subblock_gain[0] = (uint8_t)mp3_get_bits(bs, 3u);
            gr->subblock_gain[1] = (uint8_t)mp3_get_bits(bs, 3u);
            gr->subblock_gain[2] = (uint8_t)mp3_get_bits(bs, 3u);
        } else {
            gr->block_type = 0u;
            gr->mixed_block_flag = 0u;
            tables = mp3_get_bits(bs, 15u);
            gr->region_count[0] = (uint8_t)mp3_get_bits(bs, 4u);
            gr->region_count[1] = (uint8_t)mp3_get_bits(bs, 3u);
            gr->region_count[2] = 255u;
            gr->subblock_gain[0] = 0u;
            gr->subblock_gain[1] = 0u;
            gr->subblock_gain[2] = 0u;
        }

        gr->table_select[0] = (uint8_t)(tables >> 10u);
        gr->table_select[1] = (uint8_t)((tables >> 5u) & 31u);
        gr->table_select[2] = (uint8_t)(tables & 31u);
        gr->preflag = is_mpeg1 ? (uint8_t)mp3_get_bits(bs, 1u) : (uint8_t)(gr->scalefac_compress >= 500u ? 1u : 0u);
        gr->scalefac_scale = (uint8_t)mp3_get_bits(bs, 1u);
        gr->count1_table = (uint8_t)mp3_get_bits(bs, 1u);
        gr->scfsi = (uint8_t)((scfsi >> 12u) & 15u);
        scfsi <<= 4u;
        gr++;
    } while (--gr_count != 0u);

    if (bs->pos > bs->limit || part_23_sum + bs->pos > bs->limit + main_data_begin * 8u) {
        return -1;
    }

    return (int32_t)main_data_begin;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_read_scalefactors(uint8_t *scf, uint8_t *ist_pos, const uint8_t *scf_size, const uint8_t *scf_count,
                                  struct mp3_bs *bitbuf, int32_t scfsi)
{
    uint32_t i;
    uint32_t k;

    for (i = 0u; i < 4u && scf_count[i] != 0u; i++, scfsi = (int32_t)((uint32_t)scfsi << 1u)) {
        uint32_t cnt = (uint32_t)scf_count[i];
        if ((scfsi & 8) != 0) {
            for (k = 0u; k < cnt; k++) {
                scf[k] = ist_pos[k];
            }
        } else {
            uint32_t bits = (uint32_t)scf_size[i];
            if (bits == 0u) {
                for (k = 0u; k < cnt; k++) {
                    scf[k] = 0u;
                    ist_pos[k] = 0u;
                }
            } else {
                uint32_t max_scf = (scfsi < 0) ? ((1u << bits) - 1u) : 0xffffffffu;
                for (k = 0u; k < cnt; k++) {
                    uint32_t s = mp3_get_bits(bitbuf, bits);
                    ist_pos[k] = (s == max_scf) ? 0xffu : (uint8_t)s;
                    scf[k] = (uint8_t)s;
                }
            }
        }
        ist_pos += cnt;
        scf += cnt;
    }
    scf[0] = 0u;
    scf[1] = 0u;
    scf[2] = 0u;
}

static inline float mp3_ldexp_q2(float y, int32_t exp_q2)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float expfrac[4] = {
        9.31322575e-10f,
        7.83145814e-10f,
        6.58544508e-10f,
        5.53767716e-10f,
    };
    int32_t rem = exp_q2;

    if (rem <= 0) {
        return y;
    }

    do {
        uint32_t e = (rem > 120) ? 120u : (uint32_t)rem;
        y *= expfrac[e & 3u] * (float)((1u << 30u) >> (e >> 2u));
        rem -= (int32_t)e;
    } while (rem > 0);
    return y;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_decode_scalefactors(const uint8_t *hdr, uint8_t *ist_pos, struct mp3_bs *bs,
                                    const struct mp3_gr_info *gr, float *scf, uint32_t ch)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const uint8_t scf_partitions[3][28] = {
        {6, 5, 5, 5, 6, 5, 5, 5, 6, 5, 7, 3, 11, 10, 0, 0, 7, 7, 7, 0, 6, 6, 6, 3, 8, 8, 5, 0},
        {8, 9, 6, 12, 6, 9, 9, 9, 6, 9, 12, 6, 15, 18, 0, 0, 6, 15, 12, 0, 6, 12, 9, 6, 6, 18, 9, 0},
        {9, 9, 6, 12, 9, 9, 9, 9, 9, 9, 12, 6, 18, 18, 0, 0, 12, 12, 12, 0, 12, 9, 9, 6, 15, 12, 9, 0},
    };
    const uint8_t *scf_partition = scf_partitions[(gr->n_short_sfb != 0u ? 1u : 0u) + (gr->n_long_sfb == 0u ? 1u : 0u)];
    uint8_t scf_size[4];
    uint8_t iscf[40];
    uint32_t i;
    uint32_t scf_shift = (uint32_t)gr->scalefac_scale + 1u;
    int32_t gain_exp;
    int32_t scfsi = (int32_t)gr->scfsi;
    float gain;
    uint32_t total_sfb = (uint32_t)gr->n_long_sfb + (uint32_t)gr->n_short_sfb;

    if (MP3_HDR_IS_MPEG1(hdr)) {
        MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
        static const uint8_t scfc_decode[16] = {0, 1, 2, 3, 12, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19};
        uint32_t part = (uint32_t)scfc_decode[gr->scalefac_compress & 15u];
        scf_size[0] = (uint8_t)(part >> 2u);
        scf_size[1] = scf_size[0];
        scf_size[2] = (uint8_t)(part & 3u);
        scf_size[3] = scf_size[2];
    } else {
        MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
        static const uint8_t g_mod[6 * 4] = {
            5, 5, 4, 4, 5, 5, 4, 1, 4, 3, 1, 1, 5, 6, 6, 1, 4, 4, 4, 1, 4, 3, 1, 1,
        };
        uint32_t ist = (MP3_HDR_IS_I_STEREO(hdr) && ch != 0u) ? 1u : 0u;
        uint32_t k = ist * 12u;
        int32_t sfc = (int32_t)((uint32_t)gr->scalefac_compress >> ist);

        for (; k < 24u; k += 4u) {
            uint32_t m0 = (uint32_t)g_mod[k + 0u];
            uint32_t m1 = (uint32_t)g_mod[k + 1u];
            uint32_t m2 = (uint32_t)g_mod[k + 2u];
            uint32_t m3 = (uint32_t)g_mod[k + 3u];
            uint32_t modprod = m0 * m1 * m2 * m3;
            uint32_t val = (uint32_t)sfc;
            uint32_t rem = 0u;

            val = mp3_div_small(val, m3, &rem);
            scf_size[3] = (uint8_t)rem;
            val = mp3_div_small(val, m2, &rem);
            scf_size[2] = (uint8_t)rem;
            val = mp3_div_small(val, m1, &rem);
            scf_size[1] = (uint8_t)rem;
            (void)mp3_div_small(val, m0, &rem);
            scf_size[0] = (uint8_t)rem;

            sfc -= (int32_t)modprod;
            if (sfc < 0) {
                k += 4u;
                break;
            }
        }
        scf_partition += k;
        scfsi = -16;
    }

    mp3_read_scalefactors(iscf, ist_pos, scf_size, scf_partition, bs, scfsi);

    if (gr->n_short_sfb != 0u) {
        uint32_t sh = 3u - scf_shift;
        uint32_t base = (uint32_t)gr->n_long_sfb;
        uint32_t end = base + (uint32_t)gr->n_short_sfb;
        if (end > sizeof(iscf)) {
            end = (uint32_t)sizeof(iscf);
        }
        for (i = base; i + 2u < end; i += 3u) {
            iscf[i + 0u] = (uint8_t)(iscf[i + 0u] + (gr->subblock_gain[0] << sh));
            iscf[i + 1u] = (uint8_t)(iscf[i + 1u] + (gr->subblock_gain[1] << sh));
            iscf[i + 2u] = (uint8_t)(iscf[i + 2u] + (gr->subblock_gain[2] << sh));
        }
    } else if (gr->preflag != 0u) {
        MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
        static const uint8_t preamp[10] = {1, 1, 1, 1, 2, 2, 3, 3, 3, 2};
        for (i = 0u; i < 10u; i++) {
            iscf[11u + i] = (uint8_t)(iscf[11u + i] + preamp[i]);
        }
    }

    gain_exp = (int32_t)gr->global_gain + MP3_BITS_DEQUANTIZER_OUT * 4 - 210 - (MP3_HDR_IS_MS_STEREO(hdr) ? 2 : 0);
    gain = mp3_ldexp_q2((float)(1u << (MP3_MAX_SCFI / 4)), MP3_MAX_SCFI - gain_exp);
    for (i = 0u; i < total_sfb; i++) {
        scf[i] = mp3_ldexp_q2(gain, (int32_t)((uint32_t)iscf[i] << scf_shift));
    }
}

/**
 * Decodes Huffman big_values + count1 directly into dequantised float spectral lines `dst[0..576]`.
 * Zeroes `dst[rzero..576]` (and writes explicit 0.0f for count1 zero lines) and returns `rzero`
 * (number of decoded spectral lines, `0..576`).
 */
MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static uint32_t mp3_huffman(float *restrict dst_base, struct mp3_bs *bs, const struct mp3_gr_info *gr,
                            const float *restrict scf, uint32_t layer3gr_limit)
{
    float *dst = dst_base;
    float *const dst_end = dst_base + 576u;
    float one = 0.0f;
    uint32_t ireg = 0u;
    int32_t big_val_cnt = (int32_t)gr->big_values;
    const uint8_t *sfb = gr->sfbtab;
    const uint8_t *const bs_buf = bs->buf;
    uint32_t bs_end_idx = (bs->limit + 7u) >> 3u;
    uint32_t bs_idx = bs->pos >> 3u;
    uint32_t bs_cache;
    int32_t bs_sh = (int32_t)(bs->pos & 7u) - 8;
    int32_t np = 0;
    uint32_t rzero;
    uint32_t i;

    if (layer3gr_limit > bs->limit) {
        layer3gr_limit = bs->limit;
    }

    /* `maindata` has 16 zeroed guard bytes past `bs_end_idx`, so 4-byte initial load is always in bounds. */
    if (bs_idx > bs_end_idx) {
        bs_idx = bs_end_idx;
    }
    bs_cache = mpeg_load_be32(bs_buf + bs_idx) << (bs->pos & 7u);
    bs_idx += 4u;

#define MP3_PEEK_BITS(n) (bs_cache >> (32u - (n)))
#define MP3_FLUSH_BITS(n)                                                                                              \
    do {                                                                                                               \
        bs_cache <<= (n);                                                                                              \
        bs_sh += (int32_t)(n);                                                                                         \
    } while (0)
#define MP3_CHECK_BITS                                                                                                 \
    do {                                                                                                               \
        if (bs_sh >= 8) {                                                                                              \
            uint32_t b0_ = (bs_idx < bs_end_idx) ? (uint32_t)bs_buf[bs_idx] : 0u;                                      \
            uint32_t b1_ = (bs_idx + 1u < bs_end_idx) ? (uint32_t)bs_buf[bs_idx + 1u] : 0u;                            \
            bs_idx += 2u;                                                                                              \
            bs_cache |= (b0_ << (uint32_t)bs_sh) | (b1_ << (uint32_t)(bs_sh - 8));                                     \
            bs_sh -= 16;                                                                                               \
        }                                                                                                              \
        if (bs_sh >= 0) {                                                                                              \
            uint32_t b_ = (bs_idx < bs_end_idx) ? (uint32_t)bs_buf[bs_idx] : 0u;                                       \
            bs_idx++;                                                                                                  \
            bs_cache |= b_ << (uint32_t)bs_sh;                                                                         \
            bs_sh -= 8;                                                                                                \
        }                                                                                                              \
        if (bs_sh >= 0) {                                                                                              \
            uint32_t b_ = (bs_idx < bs_end_idx) ? (uint32_t)bs_buf[bs_idx] : 0u;                                       \
            bs_idx++;                                                                                                  \
            bs_cache |= b_ << (uint32_t)bs_sh;                                                                         \
            bs_sh -= 8;                                                                                                \
        }                                                                                                              \
    } while (0)
#define MP3_BSPOS ((int32_t)(bs_idx * 8u) - 24 + bs_sh)

    while (big_val_cnt > 0 && ireg < 3u) {
        uint32_t tab_num = (uint32_t)gr->table_select[ireg];
        int32_t sfb_cnt = (int32_t)gr->region_count[ireg++];
        const int16_t *restrict codebook = mp3_huff_tabs + mp3_huff_tabindex[tab_num];
        uint32_t linbits = (uint32_t)mp3_huff_linbits[tab_num];

        if (linbits != 0u) {
            do {
                int32_t pairs_to_decode;
                np = (int32_t)(*sfb >> 1u);
                if (np == 0) {
                    big_val_cnt = 0;
                    break;
                }
                sfb++;
                pairs_to_decode = (big_val_cnt < np) ? big_val_cnt : np;
                one = *scf++;
                do {
                    uint32_t j;
                    uint32_t w = 5u;
                    int32_t leaf = (int32_t)codebook[MP3_PEEK_BITS(w)];

                    if (leaf < 0) {
                        MP3_FLUSH_BITS(w);
                        w = (uint32_t)leaf & 7u;
                        leaf = (int32_t)codebook[(int32_t)MP3_PEEK_BITS(w) - (leaf >> 3)];
                        while (leaf < 0) {
                            MP3_FLUSH_BITS(w);
                            w = (uint32_t)leaf & 7u;
                            leaf = (int32_t)codebook[(int32_t)MP3_PEEK_BITS(w) - (leaf >> 3)];
                        }
                    }
                    MP3_FLUSH_BITS((uint32_t)leaf >> 8u);

                    for (j = 0u; j < 2u; j++, dst++, leaf >>= 4) {
                        uint32_t lsb = (uint32_t)leaf & 0x0fu;
                        if (lsb == 15u) {
                            float mag;
                            lsb += MP3_PEEK_BITS(linbits);
                            MP3_FLUSH_BITS(linbits);
                            MP3_CHECK_BITS;
                            mag = one * mpeg_pow43(lsb);
                            *dst = ((bs_cache & 0x80000000u) != 0u) ? -mag : mag;
                            MP3_FLUSH_BITS(1u);
                        } else if (lsb != 0u) {
                            float mag = mpeg_pow43_table[lsb] * one;
                            *dst = ((bs_cache & 0x80000000u) != 0u) ? -mag : mag;
                            MP3_FLUSH_BITS(1u);
                        } else {
                            *dst = 0.0f;
                        }
                    }
                    MP3_CHECK_BITS;
                } while (--pairs_to_decode > 0);
                big_val_cnt -= np;
            } while (big_val_cnt > 0 && --sfb_cnt >= 0);
        } else {
            do {
                int32_t pairs_to_decode;
                np = (int32_t)(*sfb >> 1u);
                if (np == 0) {
                    big_val_cnt = 0;
                    break;
                }
                sfb++;
                pairs_to_decode = (big_val_cnt < np) ? big_val_cnt : np;
                one = *scf++;
                do {
                    uint32_t j;
                    uint32_t w = 5u;
                    int32_t leaf = (int32_t)codebook[MP3_PEEK_BITS(w)];

                    if (leaf < 0) {
                        MP3_FLUSH_BITS(w);
                        w = (uint32_t)leaf & 7u;
                        leaf = (int32_t)codebook[(int32_t)MP3_PEEK_BITS(w) - (leaf >> 3)];
                        while (leaf < 0) {
                            MP3_FLUSH_BITS(w);
                            w = (uint32_t)leaf & 7u;
                            leaf = (int32_t)codebook[(int32_t)MP3_PEEK_BITS(w) - (leaf >> 3)];
                        }
                    }
                    MP3_FLUSH_BITS((uint32_t)leaf >> 8u);

                    for (j = 0u; j < 2u; j++, dst++, leaf >>= 4) {
                        uint32_t lsb = (uint32_t)leaf & 0x0fu;
                        if (lsb != 0u) {
                            float mag = mpeg_pow43_table[lsb] * one;
                            *dst = ((bs_cache & 0x80000000u) != 0u) ? -mag : mag;
                            MP3_FLUSH_BITS(1u);
                        } else {
                            *dst = 0.0f;
                        }
                    }
                    MP3_CHECK_BITS;
                } while (--pairs_to_decode > 0);
                big_val_cnt -= np;
            } while (big_val_cnt > 0 && --sfb_cnt >= 0);
        }
    }

    /* Count1 quadruples: write explicit 0.0f on zero bits so dst[0..rzero] is completely written. */
    {
        const uint8_t *restrict codebook_count1 = (gr->count1_table != 0u) ? mp3_huff_tab33 : mp3_huff_tab32;
        int32_t rem_pairs = 1 - big_val_cnt;

        while ((size_t)(dst_end - dst) >= 4u) {
            uint32_t leaf = (uint32_t)codebook_count1[MP3_PEEK_BITS(4u)];
            uint32_t code_bits;

            if ((leaf & 8u) == 0u) {
                uint32_t extra = leaf & 3u;
                uint32_t idx = (leaf >> 3u) + (extra != 0u ? ((bs_cache << 4u) >> (32u - extra)) : 0u);
                leaf = (uint32_t)codebook_count1[idx];
            }
            code_bits = leaf & 7u;
            MP3_FLUSH_BITS(code_bits);
            if (MP3_BSPOS > (int32_t)layer3gr_limit) {
                break;
            }

            if (--rem_pairs == 0) {
                rem_pairs = (int32_t)(*sfb >> 1u);
                if (rem_pairs == 0) {
                    break;
                }
                sfb++;
                one = *scf++;
            }
            if ((leaf & 128u) != 0u) {
                dst[0] = ((bs_cache & 0x80000000u) != 0u) ? -one : one;
                MP3_FLUSH_BITS(1u);
            } else {
                dst[0] = 0.0f;
            }
            if ((leaf & 64u) != 0u) {
                dst[1] = ((bs_cache & 0x80000000u) != 0u) ? -one : one;
                MP3_FLUSH_BITS(1u);
            } else {
                dst[1] = 0.0f;
            }

            if (--rem_pairs == 0) {
                rem_pairs = (int32_t)(*sfb >> 1u);
                if (rem_pairs == 0) {
                    dst[2] = 0.0f;
                    dst[3] = 0.0f;
                    dst += 2u;
                    break;
                }
                sfb++;
                one = *scf++;
            }
            if ((leaf & 32u) != 0u) {
                dst[2] = ((bs_cache & 0x80000000u) != 0u) ? -one : one;
                MP3_FLUSH_BITS(1u);
            } else {
                dst[2] = 0.0f;
            }
            if ((leaf & 16u) != 0u) {
                dst[3] = ((bs_cache & 0x80000000u) != 0u) ? -one : one;
                MP3_FLUSH_BITS(1u);
            } else {
                dst[3] = 0.0f;
            }

            dst += 4u;
            MP3_CHECK_BITS;
        }
    }

#undef MP3_PEEK_BITS
#undef MP3_FLUSH_BITS
#undef MP3_CHECK_BITS
#undef MP3_BSPOS

    bs->pos = layer3gr_limit;

    rzero = (uint32_t)(dst - dst_base);
    if (rzero > 576u) {
        rzero = 576u;
    }
    for (i = rzero; i < 576u; i++) {
        dst_base[i] = 0.0f;
    }
    return rzero;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_midside_stereo(float *restrict left, float *restrict right, uint32_t n)
{
    uint32_t i;

    for (i = 0u; i < n; i++) {
        float a = left[i];
        float b = right[i];
        left[i] = a + b;
        right[i] = a - b;
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_intensity_stereo_band(float *restrict left, float *restrict right, uint32_t n, float kl, float kr)
{
    uint32_t i;

    for (i = 0u; i < n; i++) {
        float x = left[i];
        left[i] = x * kl;
        right[i] = x * kr;
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_stereo_top_band(const float *right, const uint8_t *sfb, uint32_t nbands, int32_t max_band[3])
{
    uint32_t i;
    uint32_t k;

    max_band[0] = -1;
    max_band[1] = -1;
    max_band[2] = -1;

    for (i = 0u; i < nbands; i++) {
        uint32_t len = (uint32_t)sfb[i];
        for (k = 0u; k < len; k += 2u) {
            if (right[k] != 0.0f || right[k + 1u] != 0.0f) {
                max_band[i % 3u] = (int32_t)i;
                break;
            }
        }
        right += len;
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_intensity_stereo(float *left, float *right, uint8_t *ist_pos, const struct mp3_gr_info *gr,
                                 const uint8_t *hdr)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float g_pan[7 * 2] = {
        0.0f, 1.0f,        0.21132487f, 0.78867513f, 0.36602540f, 0.63397460f, 0.5f,
        0.5f, 0.63397460f, 0.36602540f, 0.78867513f, 0.21132487f, 1.0f,        0.0f,
    };
    int32_t max_band[3];
    uint32_t n_sfb = (uint32_t)gr->n_long_sfb + (uint32_t)gr->n_short_sfb;
    uint32_t max_blocks = (gr->n_short_sfb != 0u) ? 3u : 1u;
    uint32_t i;
    uint32_t max_pos = MP3_HDR_IS_MPEG1(hdr) ? 7u : 64u;
    uint32_t mpeg2_sh = (uint32_t)gr[1].scalefac_compress & 1u;
    const uint8_t *sfb = gr->sfbtab;

    mp3_stereo_top_band(right, sfb, n_sfb, max_band);
    if (gr->n_long_sfb != 0u) {
        int32_t m = max_band[0] > max_band[1] ? max_band[0] : max_band[1];
        m = m > max_band[2] ? m : max_band[2];
        max_band[0] = m;
        max_band[1] = m;
        max_band[2] = m;
    }
    for (i = 0u; i < max_blocks; i++) {
        uint8_t default_pos = MP3_HDR_IS_MPEG1(hdr) ? 3u : 0u;
        uint32_t itop = n_sfb - max_blocks + i;
        uint32_t prev = itop - max_blocks;
        ist_pos[itop] = (max_band[i] >= (int32_t)prev) ? default_pos : ist_pos[prev];
    }

    for (i = 0u; sfb[i] != 0u; i++) {
        uint32_t len = (uint32_t)sfb[i];
        uint32_t ipos = (uint32_t)ist_pos[i];

        if ((int32_t)i > max_band[i % 3u] && ipos < max_pos) {
            float kl;
            float kr;
            float s = MP3_HDR_IS_MS_BIT(hdr) ? 1.41421356f : 1.0f;

            if (MP3_HDR_IS_MPEG1(hdr)) {
                kl = g_pan[2u * ipos];
                kr = g_pan[2u * ipos + 1u];
            } else {
                kl = 1.0f;
                kr = mp3_ldexp_q2(1.0f, (int32_t)(((ipos + 1u) >> 1u) << mpeg2_sh));
                if ((ipos & 1u) != 0u) {
                    kl = kr;
                    kr = 1.0f;
                }
            }
            mp3_intensity_stereo_band(left, right, len, kl * s, kr * s);
        } else if (MP3_HDR_IS_MS_BIT(hdr)) {
            mp3_midside_stereo(left, right, len);
        }
        left += len;
        right += len;
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_reorder(float *restrict grbuf, float *restrict tmp, const uint8_t *sfb)
{
    const float *src = grbuf;
    float *dst = tmp;
    uint32_t len;
    uint32_t count;
    uint32_t i;

    for (; (len = (uint32_t)(*sfb)) != 0u; sfb += 3u, src += 2u * len) {
        for (i = 0u; i < len; i++, src++) {
            *dst++ = src[0u];
            *dst++ = src[len];
            *dst++ = src[2u * len];
        }
    }
    count = (uint32_t)(dst - tmp);
    for (i = 0u; i < count; i++) {
        grbuf[i] = tmp[i];
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_antialias(float *restrict grbuf, uint32_t nbands)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float g_aa0[8] = {
        0.85749293f, 0.88174200f, 0.94962865f, 0.98331459f, 0.99551782f, 0.99916056f, 0.99989920f, 0.99999316f,
    };
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float g_aa1[8] = {
        0.51449576f, 0.47173197f, 0.31337745f, 0.18191320f, 0.09457419f, 0.04096558f, 0.01419856f, 0.00369997f,
    };
    uint32_t b;

    for (b = 0u; b < nbands; b++, grbuf += 18u) {
        uint32_t i;
        MPEG_MUST_ITERATE(8, 8, 8)
        for (i = 0u; i < 8u; i++) {
            float u = grbuf[18u + i];
            float d = grbuf[17u - i];
            float c0 = g_aa0[i];
            float c1 = g_aa1[i];
            grbuf[18u + i] = u * c0 - d * c1;
            grbuf[17u - i] = u * c1 + d * c0;
        }
    }
}

MPEG_ALWAYS_INLINE(mp3_dct3_9)
static inline void mp3_dct3_9(float *restrict y)
{
    float s0 = y[0];
    float s2 = y[2];
    float s4 = y[4];
    float s6 = y[6];
    float s8 = y[8];
    float t0 = s0 + s6 * 0.5f;
    float t4;
    float t2;
    float s1;
    float s3;
    float s5;
    float s7;

    s0 -= s6;
    t4 = (s4 + s2) * 0.93969262f;
    t2 = (s8 + s2) * 0.76604444f;
    s6 = (s4 - s8) * 0.17364818f;
    s4 += s8 - s2;

    s2 = s0 - s4 * 0.5f;
    y[4] = s4 + s0;
    s8 = t0 - t2 + s6;
    s0 = t0 - t4 + t2;
    s4 = t0 + t4 - s6;

    s1 = y[1];
    s3 = y[3];
    s5 = y[5];
    s7 = y[7];

    s3 *= 0.86602540f;
    t0 = (s5 + s1) * 0.98480775f;
    t4 = (s5 - s7) * 0.34202014f;
    t2 = (s1 + s7) * 0.64278761f;
    s1 = (s1 - s5 - s7) * 0.86602540f;

    s5 = t0 - s3 - t2;
    s7 = t4 - s3 - t0;
    s3 = t4 + s3 - t2;

    y[0] = s4 - s7;
    y[1] = s2 + s1;
    y[2] = s0 - s3;
    y[3] = s8 + s5;
    y[5] = s8 - s5;
    y[6] = s0 + s3;
    y[7] = s2 - s1;
    y[8] = s4 + s7;
}

/**
 * Long-block IMDCT-36 over `nbands` subbands, skipping full DCT work on subbands >= `active_bands`:
 * - `0 .. active_bands`: full 9-pt DCT IMDCT + window + overlap-add
 * - `active_bands .. prev_bands`: window out previous granule's overlap and zero overlap
 * - `prev_bands .. nbands`: already zero in both `grbuf` and `overlap` (0 cycles)
 */
MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_imdct36(float *restrict grbuf, float *restrict overlap, const float *restrict window, uint32_t nbands,
                        uint32_t active_bands, uint32_t prev_bands)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float g_twid9[18] = {
        0.73727734f, 0.79335334f, 0.84339145f, 0.88701083f, 0.92387953f, 0.95371695f,
        0.97629601f, 0.99144486f, 0.99904822f, 0.67559021f, 0.60876143f, 0.53729961f,
        0.46174861f, 0.38268343f, 0.30070580f, 0.21643961f, 0.13052619f, 0.04361938f,
    };
    uint32_t full_bands = mp3_min_u32(nbands, active_bands);
    uint32_t drain_bands = mp3_min_u32(nbands, prev_bands);
    uint32_t j;
    uint32_t i;

    for (j = 0u; j < full_bands; j++, grbuf += 18u, overlap += 9u) {
        float co[9];
        float si[9];

        co[0] = -grbuf[0];
        si[0] = grbuf[17];
        MPEG_MUST_ITERATE(4, 4, 4)
        for (i = 0u; i < 4u; i++) {
            float g1 = grbuf[4u * i + 1u];
            float g2 = grbuf[4u * i + 2u];
            float g3 = grbuf[4u * i + 3u];
            float g4 = grbuf[4u * i + 4u];
            si[8u - 2u * i] = g1 - g2;
            co[1u + 2u * i] = g1 + g2;
            si[7u - 2u * i] = g4 - g3;
            co[2u + 2u * i] = -(g3 + g4);
        }

        mp3_dct3_9(co);
        mp3_dct3_9(si);

        si[1] = -si[1];
        si[3] = -si[3];
        si[5] = -si[5];
        si[7] = -si[7];

        MPEG_MUST_ITERATE(9, 9, 9)
        for (i = 0u; i < 9u; i++) {
            float ovl = overlap[i];
            float c = co[i];
            float s = si[i];
            float t0 = g_twid9[i];
            float t1 = g_twid9[9u + i];
            float w0 = window[i];
            float w1 = window[9u + i];
            float sum = c * t1 + s * t0;

            overlap[i] = c * t0 - s * t1;
            grbuf[i] = ovl * w0 - sum * w1;
            grbuf[17u - i] = ovl * w1 + sum * w0;
        }
    }

    for (; j < drain_bands; j++, grbuf += 18u, overlap += 9u) {
        MPEG_MUST_ITERATE(9, 9, 9)
        for (i = 0u; i < 9u; i++) {
            float ovl = overlap[i];
            overlap[i] = 0.0f;
            grbuf[i] = ovl * window[i];
            grbuf[17u - i] = ovl * window[9u + i];
        }
    }
}

MPEG_ALWAYS_INLINE(mp3_idct3)
static inline void mp3_idct3(float x0, float x1, float x2, float *restrict dst)
{
    float m1 = x1 * 0.86602540f;
    float a1 = x0 - x2 * 0.5f;
    dst[1] = x0 + x2;
    dst[0] = a1 + m1;
    dst[2] = a1 - m1;
}

MPEG_ALWAYS_INLINE(mp3_imdct12)
static inline void mp3_imdct12(const float *restrict x, float *restrict dst, float *restrict overlap)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float g_twid3[6] = {
        0.79335334f, 0.92387953f, 0.99144486f, 0.60876143f, 0.38268343f, 0.13052619f,
    };
    float co[3];
    float si[3];
    uint32_t i;

    mp3_idct3(-x[0], x[6] + x[3], x[12] + x[9], co);
    mp3_idct3(x[15], x[12] - x[9], x[6] - x[3], si);
    si[1] = -si[1];

    MPEG_MUST_ITERATE(3, 3, 3)
    for (i = 0u; i < 3u; i++) {
        float ovl = overlap[i];
        float sum = co[i] * g_twid3[3u + i] + si[i] * g_twid3[i];
        overlap[i] = co[i] * g_twid3[i] - si[i] * g_twid3[3u + i];
        dst[i] = ovl * g_twid3[2u - i] - sum * g_twid3[5u - i];
        dst[5u - i] = ovl * g_twid3[5u - i] + sum * g_twid3[2u - i];
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_imdct_short(float *restrict grbuf, float *restrict overlap, uint32_t nbands)
{
    uint32_t b;
    uint32_t i;

    for (b = 0u; b < nbands; b++, overlap += 9u, grbuf += 18u) {
        float tmp[18];

        MPEG_MUST_ITERATE(18, 18, 18)
        for (i = 0u; i < 18u; i++) {
            tmp[i] = grbuf[i];
        }
        MPEG_MUST_ITERATE(6, 6, 6)
        for (i = 0u; i < 6u; i++) {
            grbuf[i] = overlap[i];
        }
        mp3_imdct12(tmp, grbuf + 6u, overlap + 6u);
        mp3_imdct12(tmp + 1u, grbuf + 12u, overlap + 6u);
        mp3_imdct12(tmp + 2u, overlap, overlap + 6u);
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_change_sign(float *restrict grbuf, uint32_t active_bands)
{
    uint32_t b;
    uint32_t i;

    for (b = 1u; b < active_bands; b += 2u) {
        float *restrict band = grbuf + b * 18u;
        MPEG_MUST_ITERATE(9, 9, 9)
        for (i = 1u; i < 18u; i += 2u) {
            band[i] = -band[i];
        }
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static uint32_t mp3_imdct_gr(float *restrict grbuf, float *restrict overlap, uint32_t block_type, uint32_t n_long_bands,
                             uint32_t active_bands, uint32_t prev_bands)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float g_mdct_window[2][18] = {
        {
            0.99904822f,
            0.99144486f,
            0.97629601f,
            0.95371695f,
            0.92387953f,
            0.88701083f,
            0.84339145f,
            0.79335334f,
            0.73727734f,
            0.04361938f,
            0.13052619f,
            0.21643961f,
            0.30070580f,
            0.38268343f,
            0.46174861f,
            0.53729961f,
            0.60876143f,
            0.67559021f,
        },
        {
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            0.99144486f,
            0.92387953f,
            0.79335334f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.13052619f,
            0.38268343f,
            0.60876143f,
        },
    };
    uint32_t out_bands = mp3_max_u32(active_bands, prev_bands);

    if (n_long_bands != 0u) {
        mp3_imdct36(grbuf, overlap, g_mdct_window[0], n_long_bands, active_bands, prev_bands);
        grbuf += 18u * n_long_bands;
        overlap += 9u * n_long_bands;
        active_bands = (active_bands > n_long_bands) ? (active_bands - n_long_bands) : 0u;
        prev_bands = (prev_bands > n_long_bands) ? (prev_bands - n_long_bands) : 0u;
    }

    if (block_type == MP3_SHORT_BLOCK_TYPE) {
        mp3_imdct_short(grbuf, overlap, 32u - n_long_bands);
        return 32u;
    }

    mp3_imdct36(grbuf, overlap, g_mdct_window[block_type == MP3_STOP_BLOCK_TYPE ? 1u : 0u], 32u - n_long_bands,
                active_bands, prev_bands);
    return out_bands;
}

MPEG_DSP_LINKAGE void mpeg_mp3_dct32_pass1_row(const float *restrict r0, const float *restrict r1, const float *restrict r2,
                              const float *restrict r3, float *restrict t0, float *restrict t1, float *restrict t2,
                              float *restrict t3, float s0, float s1, float s2);
MPEG_DSP_LINKAGE void mpeg_mp3_dct32_pass3_row(const float *restrict t0, const float *restrict t1a, const float *restrict t1b,
                              const float *restrict t2a, const float *restrict t2b, const float *restrict t3a,
                              const float *restrict t3b, float *restrict d0, float *restrict d1, float *restrict d2,
                              float *restrict d3);

/**
 * Pass 1 row butterfly of `mp3_dct32`, kept out-of-line (`MPEG_DSP_LINKAGE`: external on TI CGT) so it preserves
 * `restrict` on all 8 row slices and keeps each 18-slot inner loop as a compact, interruptible
 * `SPLOOPD` schedule.
 */
MPEG_NOINLINE(mpeg_mp3_dct32_pass1_row)
MPEG_INTERRUPTIBLE(mpeg_mp3_dct32_pass1_row)
MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_mp3_dct32_pass1_row(const float *restrict r0, const float *restrict r1, const float *restrict r2,
                              const float *restrict r3, float *restrict t0, float *restrict t1, float *restrict t2,
                              float *restrict t3, float s0, float s1, float s2)
{
    uint32_t k;

    MPEG_NASSERT(((uintptr_t)r0 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)r1 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)r2 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)r3 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t0 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t1 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t2 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t3 & 7u) == 0u);

    MPEG_MUST_ITERATE(18, 18, 18)
    for (k = 0u; k < 18u; k++) {
        float x0 = r0[k];
        float x1 = r1[k];
        float x2 = r2[k];
        float x3 = r3[k];
        float a0 = x0 + x3;
        float a1 = x1 + x2;
        float a2 = (x1 - x2) * s0;
        float a3 = (x0 - x3) * s1;

        t0[k] = a0 + a1;
        t1[k] = (a0 - a1) * s2;
        t2[k] = a3 + a2;
        t3[k] = (a3 - a2) * s2;
    }
}

/**
 * Pass 3 row recombination of `mp3_dct32`, kept out-of-line with `MPEG_DSP_LINKAGE` for the same
 * `restrict` and `SPLOOPD` scheduling reason as `mpeg_mp3_dct32_pass1_row`.
 */
MPEG_NOINLINE(mpeg_mp3_dct32_pass3_row)
MPEG_INTERRUPTIBLE(mpeg_mp3_dct32_pass3_row)
MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
MPEG_DSP_LINKAGE void mpeg_mp3_dct32_pass3_row(const float *restrict t0, const float *restrict t1a, const float *restrict t1b,
                              const float *restrict t2a, const float *restrict t2b, const float *restrict t3a,
                              const float *restrict t3b, float *restrict d0, float *restrict d1, float *restrict d2,
                              float *restrict d3)
{
    uint32_t k;

    MPEG_NASSERT(((uintptr_t)t0 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t1a & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t1b & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t2a & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t2b & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t3a & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)t3b & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)d0 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)d1 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)d2 & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)d3 & 7u) == 0u);

    MPEG_MUST_ITERATE(18, 18, 18)
    for (k = 0u; k < 18u; k++) {
        float s = t3a[k] + t3b[k];
        d0[k] = t0[k];
        d1[k] = t2a[k] + s;
        d2[k] = t1a[k] + t1b[k];
        d3[k] = t2b[k] + s;
    }
}

/**
 * 32-point fast DCT-II over 18 time slots, structured with `k = 0..17` (contiguous 8-byte-aligned
 * stride-1 rows) as the inner loop so TI CGT emits `LDDW`/`STDW` `SPLOOPD` schedules across all
 * three passes (butterfly, 4x DCT-8, post-add). Uses `work[576]` (`4 * 8 * 18` floats).
 */
MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_dct32(float *restrict grbuf, float *restrict work)
{
    MPEG_CONST_SECTION(MPEG_MP3_CONST_SECTION)
    static const float g_sec[24] = {
        10.19000816f, 0.50060302f, 0.50241929f, 3.40760851f, 0.50547093f, 0.52249861f, 2.05778098f, 0.51544732f,
        0.56694406f,  1.48416460f, 0.53104258f, 0.64682180f, 1.16943991f, 0.55310392f, 0.78815460f, 0.97256821f,
        0.58293498f,  1.06067765f, 0.83934963f, 0.62250412f, 1.72244716f, 0.74453628f, 0.67480832f, 5.10114861f,
    };
    uint32_t i;
    uint32_t k;

    MPEG_NASSERT(((uintptr_t)grbuf & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)work & 7u) == 0u);

    /* Pass 1: 8-group outer butterfly across 18 contiguous time slots. */
    MPEG_MUST_ITERATE(8, 8, 8)
    for (i = 0u; i < 8u; i++) {
        mpeg_mp3_dct32_pass1_row(grbuf + i * 18u, grbuf + (15u - i) * 18u, grbuf + (16u + i) * 18u,
                                 grbuf + (31u - i) * 18u, work + i * 18u, work + (8u + i) * 18u, work + (16u + i) * 18u,
                                 work + (24u + i) * 18u, g_sec[3u * i + 0u], g_sec[3u * i + 1u], g_sec[3u * i + 2u]);
    }

    /* Pass 2: 4x 8-point DCT across 18 contiguous time slots (in-place on `work`).
     * Split into butterfly + even 4-pt DCT + odd 4-pt DCT so every inner loop fits cleanly in
     * TI C674x SPLOOPD without register-pressure spills or DINT/RINT interrupt hold-offs. */
    MPEG_MUST_ITERATE(4, 4, 4)
    for (i = 0u; i < 4u; i++) {
        float *restrict b0 = work + (i * 8u + 0u) * 18u;
        float *restrict b1 = work + (i * 8u + 1u) * 18u;
        float *restrict b2 = work + (i * 8u + 2u) * 18u;
        float *restrict b3 = work + (i * 8u + 3u) * 18u;
        float *restrict b4 = work + (i * 8u + 4u) * 18u;
        float *restrict b5 = work + (i * 8u + 5u) * 18u;
        float *restrict b6 = work + (i * 8u + 6u) * 18u;
        float *restrict b7 = work + (i * 8u + 7u) * 18u;

        MPEG_NASSERT(((uintptr_t)b0 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)b1 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)b2 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)b3 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)b4 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)b5 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)b6 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)b7 & 7u) == 0u);

        /* Pass 2a: even/odd split (`b0,b2,b4,b6` <- sums, `b1,b3,b5,b7` <- diffs), 2 slots/iter. */
        MPEG_MUST_ITERATE(9, 9, 9)
        for (k = 0u; k < 18u; k += 2u) {
            mpeg_f2_t p0 = mpeg_f2_load(b0 + k);
            mpeg_f2_t p1 = mpeg_f2_load(b1 + k);
            mpeg_f2_t p2 = mpeg_f2_load(b2 + k);
            mpeg_f2_t p3 = mpeg_f2_load(b3 + k);
            mpeg_f2_t p4 = mpeg_f2_load(b4 + k);
            mpeg_f2_t p5 = mpeg_f2_load(b5 + k);
            mpeg_f2_t p6 = mpeg_f2_load(b6 + k);
            mpeg_f2_t p7 = mpeg_f2_load(b7 + k);

            mpeg_f2_store(b0 + k, mpeg_f2_lo(p0) + mpeg_f2_lo(p7), mpeg_f2_hi(p0) + mpeg_f2_hi(p7));
            mpeg_f2_store(b1 + k, mpeg_f2_lo(p0) - mpeg_f2_lo(p7), mpeg_f2_hi(p0) - mpeg_f2_hi(p7));
            mpeg_f2_store(b2 + k, mpeg_f2_lo(p1) + mpeg_f2_lo(p6), mpeg_f2_hi(p1) + mpeg_f2_hi(p6));
            mpeg_f2_store(b3 + k, mpeg_f2_lo(p1) - mpeg_f2_lo(p6), mpeg_f2_hi(p1) - mpeg_f2_hi(p6));
            mpeg_f2_store(b4 + k, mpeg_f2_lo(p2) + mpeg_f2_lo(p5), mpeg_f2_hi(p2) + mpeg_f2_hi(p5));
            mpeg_f2_store(b5 + k, mpeg_f2_lo(p2) - mpeg_f2_lo(p5), mpeg_f2_hi(p2) - mpeg_f2_hi(p5));
            mpeg_f2_store(b6 + k, mpeg_f2_lo(p3) + mpeg_f2_lo(p4), mpeg_f2_hi(p3) + mpeg_f2_hi(p4));
            mpeg_f2_store(b7 + k, mpeg_f2_lo(p3) - mpeg_f2_lo(p4), mpeg_f2_hi(p3) - mpeg_f2_hi(p4));
        }

        /* Pass 2b: even 4-point DCT in-place on `b0, b2, b4, b6`. */
        MPEG_MUST_ITERATE(18, 18, 18)
        for (k = 0u; k < 18u; k++) {
            float e0 = b0[k];
            float e1 = b2[k];
            float e2 = b4[k];
            float e3 = b6[k];
            float a4 = e0 - e3;
            float a0 = e0 + e3;
            float a3 = e1 - e2;
            float a1 = e1 + e2;
            float t3 = (a3 + a4) * 0.70710677f;

            b0[k] = a0 + a1;
            b4[k] = (a0 - a1) * 0.70710677f;
            b2[k] = (a4 + t3) * 0.54119611f;
            b6[k] = (a4 - t3) * 1.30656302f;
        }

        /* Pass 2c: odd 4-point DCT in-place on `b1, b3, b5, b7`. */
        MPEG_MUST_ITERATE(18, 18, 18)
        for (k = 0u; k < 18u; k++) {
            float xt = b1[k];
            float x7 = b3[k];
            float x6 = b5[k];
            float x5 = b7[k];
            float u5 = x5 + x6;
            float u6 = (x6 + x7) * 0.70710677f;
            float u7 = x7 + xt;
            float u0;

            u5 -= u7 * 0.198912367f;
            u7 += u5 * 0.382683432f;
            u5 -= u7 * 0.198912367f;
            u0 = xt - u6;
            xt += u6;

            b1[k] = (xt + u7) * 0.50979561f;
            b3[k] = (u0 - u5) * 0.60134488f;
            b5[k] = (u0 + u5) * 0.89997619f;
            b7[k] = (xt - u7) * 2.56291556f;
        }
    }

    /* Pass 3: post-add recombining back into `grbuf[0..31][0..17]`. */
    MPEG_MUST_ITERATE(7, 7, 7)
    for (i = 0u; i < 7u; i++) {
        mpeg_mp3_dct32_pass3_row(work + i * 18u, work + (8u + i) * 18u, work + (9u + i) * 18u, work + (16u + i) * 18u,
                                 work + (17u + i) * 18u, work + (24u + i) * 18u, work + (25u + i) * 18u,
                                 grbuf + (4u * i + 0u) * 18u, grbuf + (4u * i + 1u) * 18u, grbuf + (4u * i + 2u) * 18u,
                                 grbuf + (4u * i + 3u) * 18u);
    }

    {
        const float *restrict t0 = work + 7u * 18u;
        const float *restrict t1 = work + 15u * 18u;
        const float *restrict t2 = work + 23u * 18u;
        const float *restrict t3 = work + 31u * 18u;
        float *restrict d0 = grbuf + 28u * 18u;
        float *restrict d1 = grbuf + 29u * 18u;
        float *restrict d2 = grbuf + 30u * 18u;
        float *restrict d3 = grbuf + 31u * 18u;

        MPEG_NASSERT(((uintptr_t)t0 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)t1 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)t2 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)t3 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)d0 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)d1 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)d2 & 7u) == 0u);
        MPEG_NASSERT(((uintptr_t)d3 & 7u) == 0u);

        MPEG_MUST_ITERATE(18, 18, 18)
        for (k = 0u; k < 18u; k++) {
            d0[k] = t0[k];
            d1[k] = t2[k] + t3[k];
            d2[k] = t1[k];
            d3[k] = t3[k];
        }
    }
}

/**
 * Evaluates samples `out[0]` and `out[16]` of one channel/slot from the 16-row circular QMF ring
 * starting at `base_row` (rows `(base_row + m) & 15` for `m = 0..14`), col `col_a = 60 + ch` and
 * `col_b = 62 + ch`.
 */
MPEG_ALWAYS_INLINE(mp3_synth_pair_ring)
static inline void mp3_synth_pair_ring(const float qmf[16][64], uint32_t base_row, uint32_t ch, float *out0,
                                       float *out16)
{
    uint32_t ca = 60u + ch;
    uint32_t cb = 62u + ch;
    float a;
    float b;

    a = (qmf[(base_row + 14u) & 15u][ca] - qmf[(base_row + 0u) & 15u][ca]) * mp3_synth_pair_a[0];
    a += (qmf[(base_row + 1u) & 15u][ca] + qmf[(base_row + 13u) & 15u][ca]) * mp3_synth_pair_a[1];
    a += (qmf[(base_row + 12u) & 15u][ca] - qmf[(base_row + 2u) & 15u][ca]) * mp3_synth_pair_a[2];
    a += (qmf[(base_row + 3u) & 15u][ca] + qmf[(base_row + 11u) & 15u][ca]) * mp3_synth_pair_a[3];
    a += (qmf[(base_row + 10u) & 15u][ca] - qmf[(base_row + 4u) & 15u][ca]) * mp3_synth_pair_a[4];
    a += (qmf[(base_row + 5u) & 15u][ca] + qmf[(base_row + 9u) & 15u][ca]) * mp3_synth_pair_a[5];
    a += (qmf[(base_row + 8u) & 15u][ca] - qmf[(base_row + 6u) & 15u][ca]) * mp3_synth_pair_a[6];
    a += qmf[(base_row + 7u) & 15u][ca] * mp3_synth_pair_a[7];
    *out0 = a;

    b = qmf[(base_row + 0u) & 15u][cb] * mp3_synth_pair_b[0];
    b += qmf[(base_row + 2u) & 15u][cb] * mp3_synth_pair_b[1];
    b += qmf[(base_row + 4u) & 15u][cb] * mp3_synth_pair_b[2];
    b += qmf[(base_row + 6u) & 15u][cb] * mp3_synth_pair_b[3];
    b += qmf[(base_row + 8u) & 15u][cb] * mp3_synth_pair_b[4];
    b += qmf[(base_row + 10u) & 15u][cb] * mp3_synth_pair_b[5];
    b += qmf[(base_row + 12u) & 15u][cb] * mp3_synth_pair_b[6];
    b += qmf[(base_row + 14u) & 15u][cb] * mp3_synth_pair_b[7];
    *out16 = b;
}

/**
 * Polyphase synthesis of two consecutive time slots (64 stereo samples) using the circular 16-row
 * `qmf_state` ring buffer (zero state copies). Transposed outer `k = 0..7` / inner `i = 0..14`
 * loops let TI CGT emit compact, interruptible `SPLOOP` schedules at 2 `MPYSP`/cycle.
 */
MPEG_INTERRUPTIBLE(mp3_synth_two_slots)
MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_synth_two_slots(float qmf[16][64], uint32_t head, const float *restrict xl, const float *restrict xr,
                                float *restrict out_l, float *restrict out_r, float *restrict acc_buf)
{
    uint32_t row_prev = (head + 15u) & 15u;
    uint32_t row_next = (head + 1u) & 15u; /* holds history row (head - 15) until overwritten */
    /* Not `restrict`: the edge samples and taps below read these rows back through `qmf`, and a
     * `restrict` row pointer let cl6x sink the `qp[60..63]` stores below the reads of samples 32
     * and 48. */
    float *qp = qmf[head];
    float *qprev = qmf[row_prev];
    float *qnext = qmf[row_next];
    /* Not `restrict`: both are slices of `acc_buf`, which already is, in this same block. */
    float *acc_a = acc_buf; /* 15 * 4 = 60 floats */
    float *acc_b = acc_buf + 60u; /* 15 * 4 = 60 floats */
    uint32_t i;
    uint32_t k;

    MPEG_NASSERT(((uintptr_t)qmf & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)acc_a & 7u) == 0u);
    MPEG_NASSERT(((uintptr_t)acc_b & 7u) == 0u);
    qp[60] = xl[18u * 16u];
    qp[61] = xr[18u * 16u];
    qp[62] = xl[0];
    qp[63] = xr[0];

    mp3_synth_pair_ring((const float (*)[64])qmf, row_next, 0u, &out_l[0], &out_l[16]);
    mp3_synth_pair_ring((const float (*)[64])qmf, row_next, 1u, &out_r[0], &out_r[16]);
    mp3_synth_pair_ring((const float (*)[64])qmf, (head + 2u) & 15u, 0u, &out_l[32], &out_l[48]);
    mp3_synth_pair_ring((const float (*)[64])qmf, (head + 2u) & 15u, 1u, &out_r[32], &out_r[48]);

    qnext[60] = xl[1u + 18u * 16u];
    qnext[61] = xr[1u + 18u * 16u];
    qnext[62] = xl[1];
    qnext[63] = xr[1];

    /* Scatter current (`head`) and previous (`head - 1`) bands into ring before synthesis reads. */
    MPEG_MUST_ITERATE(15, 15, 15)
    for (i = 0u; i < 15u; i++) {
        uint32_t off = 4u * i;
        uint32_t hi = 18u * (31u - i);
        uint32_t lo = 18u * (1u + i);
        mpeg_f2_t lhi = mpeg_f2_load(xl + hi);
        mpeg_f2_t rhi = mpeg_f2_load(xr + hi);

        mpeg_f2_store(qp + off, mpeg_f2_lo(lhi), mpeg_f2_lo(rhi));
        mpeg_f2_store(qp + off + 2u, mpeg_f2_hi(lhi), mpeg_f2_hi(rhi));
        mpeg_f2_store(qprev + off + 2u, xl[lo], xr[lo]);
    }

    /* Tap k = 0 (even): reads `qp` and old `qnext` (row head - 15), initialising `acc_a`/`acc_b`. */
    {
        const float *restrict vz = qp;
        const float *restrict vy = qnext;
        const float (*restrict wk)[2] = mp3_synth_win[0];

        MPEG_MUST_ITERATE(15, 15, 15)
        for (i = 0u; i < 15u; i++) {
            uint32_t o = 4u * i;
            mpeg_f2_t w = mpeg_f2_load(wk[i]);
            mpeg_f2_t z01 = mpeg_f2_load(vz + o);
            mpeg_f2_t z23 = mpeg_f2_load(vz + o + 2u);
            mpeg_f2_t y01 = mpeg_f2_load(vy + o);
            mpeg_f2_t y23 = mpeg_f2_load(vy + o + 2u);
            float w0 = mpeg_f2_lo(w);
            float w1 = mpeg_f2_hi(w);
            float z0 = mpeg_f2_lo(z01);
            float z1 = mpeg_f2_hi(z01);
            float z2 = mpeg_f2_lo(z23);
            float z3 = mpeg_f2_hi(z23);
            float y0 = mpeg_f2_lo(y01);
            float y1 = mpeg_f2_hi(y01);
            float y2 = mpeg_f2_lo(y23);
            float y3 = mpeg_f2_hi(y23);

            mpeg_f2_store(acc_b + o, z0 * w1 + y0 * w0, z1 * w1 + y1 * w0);
            mpeg_f2_store(acc_a + o, z0 * w0 - y0 * w1, z1 * w0 - y1 * w1);
            mpeg_f2_store(acc_b + o + 2u, z2 * w1 + y2 * w0, z3 * w1 + y3 * w0);
            mpeg_f2_store(acc_a + o + 2u, z2 * w0 - y2 * w1, z3 * w0 - y3 * w1);
        }
    }

    /* Old row (head - 15) is now dead; store next-pair slot (head + 1) cols +0/+1 into `qnext`. */
    MPEG_MUST_ITERATE(15, 15, 15)
    for (i = 0u; i < 15u; i++) {
        uint32_t off = 4u * i;
        uint32_t lo = 1u + 18u * (1u + i);
        mpeg_f2_store(qnext + off, xl[lo], xr[lo]);
    }

    /* Tap k = 1 (odd): `a += vy*w1 - vz*w0`, `b += vz*w1 + vy*w0`. */
    {
        const float *restrict vz = qmf[(head + 15u) & 15u];
        const float *restrict vy = qmf[(head + 2u) & 15u];
        const float (*restrict wk)[2] = mp3_synth_win[1];

        MPEG_MUST_ITERATE(15, 15, 15)
        for (i = 0u; i < 15u; i++) {
            uint32_t o = 4u * i;
            mpeg_f2_t w = mpeg_f2_load(wk[i]);
            mpeg_f2_t z01 = mpeg_f2_load(vz + o);
            mpeg_f2_t z23 = mpeg_f2_load(vz + o + 2u);
            mpeg_f2_t y01 = mpeg_f2_load(vy + o);
            mpeg_f2_t y23 = mpeg_f2_load(vy + o + 2u);
            mpeg_f2_t b01 = mpeg_f2_load(acc_b + o);
            mpeg_f2_t a01 = mpeg_f2_load(acc_a + o);
            mpeg_f2_t b23 = mpeg_f2_load(acc_b + o + 2u);
            mpeg_f2_t a23 = mpeg_f2_load(acc_a + o + 2u);
            float w0 = mpeg_f2_lo(w);
            float w1 = mpeg_f2_hi(w);
            float z0 = mpeg_f2_lo(z01);
            float z1 = mpeg_f2_hi(z01);
            float z2 = mpeg_f2_lo(z23);
            float z3 = mpeg_f2_hi(z23);
            float y0 = mpeg_f2_lo(y01);
            float y1 = mpeg_f2_hi(y01);
            float y2 = mpeg_f2_lo(y23);
            float y3 = mpeg_f2_hi(y23);

            mpeg_f2_store(acc_b + o, mpeg_f2_lo(b01) + (z0 * w1 + y0 * w0), mpeg_f2_hi(b01) + (z1 * w1 + y1 * w0));
            mpeg_f2_store(acc_a + o, mpeg_f2_lo(a01) + (y0 * w1 - z0 * w0), mpeg_f2_hi(a01) + (y1 * w1 - z1 * w0));
            mpeg_f2_store(acc_b + o + 2u, mpeg_f2_lo(b23) + (z2 * w1 + y2 * w0), mpeg_f2_hi(b23) + (z3 * w1 + y3 * w0));
            mpeg_f2_store(acc_a + o + 2u, mpeg_f2_lo(a23) + (y2 * w1 - z2 * w0), mpeg_f2_hi(a23) + (y3 * w1 - z3 * w0));
        }
    }

    /* Remaining tap pairs k = (2,3), (4,5), (6,7): even then odd. */
    MPEG_MUST_ITERATE(3, 3, 3)
    for (k = 2u; k < 8u; k += 2u) {
        const float *restrict vz_e = qmf[(head - k) & 15u];
        const float *restrict vy_e = qmf[(head + 1u + k) & 15u];
        const float (*restrict wk_e)[2] = mp3_synth_win[k];
        const float *restrict vz_o = qmf[(head - (k + 1u)) & 15u];
        const float *restrict vy_o = qmf[(head + 2u + k) & 15u];
        const float (*restrict wk_o)[2] = mp3_synth_win[k + 1u];

        MPEG_MUST_ITERATE(15, 15, 15)
        for (i = 0u; i < 15u; i++) {
            uint32_t o = 4u * i;
            mpeg_f2_t w = mpeg_f2_load(wk_e[i]);
            mpeg_f2_t z01 = mpeg_f2_load(vz_e + o);
            mpeg_f2_t z23 = mpeg_f2_load(vz_e + o + 2u);
            mpeg_f2_t y01 = mpeg_f2_load(vy_e + o);
            mpeg_f2_t y23 = mpeg_f2_load(vy_e + o + 2u);
            mpeg_f2_t b01 = mpeg_f2_load(acc_b + o);
            mpeg_f2_t a01 = mpeg_f2_load(acc_a + o);
            mpeg_f2_t b23 = mpeg_f2_load(acc_b + o + 2u);
            mpeg_f2_t a23 = mpeg_f2_load(acc_a + o + 2u);
            float w0 = mpeg_f2_lo(w);
            float w1 = mpeg_f2_hi(w);
            float z0 = mpeg_f2_lo(z01);
            float z1 = mpeg_f2_hi(z01);
            float z2 = mpeg_f2_lo(z23);
            float z3 = mpeg_f2_hi(z23);
            float y0 = mpeg_f2_lo(y01);
            float y1 = mpeg_f2_hi(y01);
            float y2 = mpeg_f2_lo(y23);
            float y3 = mpeg_f2_hi(y23);

            mpeg_f2_store(acc_b + o, mpeg_f2_lo(b01) + (z0 * w1 + y0 * w0), mpeg_f2_hi(b01) + (z1 * w1 + y1 * w0));
            mpeg_f2_store(acc_a + o, mpeg_f2_lo(a01) + (z0 * w0 - y0 * w1), mpeg_f2_hi(a01) + (z1 * w0 - y1 * w1));
            mpeg_f2_store(acc_b + o + 2u, mpeg_f2_lo(b23) + (z2 * w1 + y2 * w0), mpeg_f2_hi(b23) + (z3 * w1 + y3 * w0));
            mpeg_f2_store(acc_a + o + 2u, mpeg_f2_lo(a23) + (z2 * w0 - y2 * w1), mpeg_f2_hi(a23) + (z3 * w0 - y3 * w1));
        }

        MPEG_MUST_ITERATE(15, 15, 15)
        for (i = 0u; i < 15u; i++) {
            uint32_t o = 4u * i;
            mpeg_f2_t w = mpeg_f2_load(wk_o[i]);
            mpeg_f2_t z01 = mpeg_f2_load(vz_o + o);
            mpeg_f2_t z23 = mpeg_f2_load(vz_o + o + 2u);
            mpeg_f2_t y01 = mpeg_f2_load(vy_o + o);
            mpeg_f2_t y23 = mpeg_f2_load(vy_o + o + 2u);
            mpeg_f2_t b01 = mpeg_f2_load(acc_b + o);
            mpeg_f2_t a01 = mpeg_f2_load(acc_a + o);
            mpeg_f2_t b23 = mpeg_f2_load(acc_b + o + 2u);
            mpeg_f2_t a23 = mpeg_f2_load(acc_a + o + 2u);
            float w0 = mpeg_f2_lo(w);
            float w1 = mpeg_f2_hi(w);
            float z0 = mpeg_f2_lo(z01);
            float z1 = mpeg_f2_hi(z01);
            float z2 = mpeg_f2_lo(z23);
            float z3 = mpeg_f2_hi(z23);
            float y0 = mpeg_f2_lo(y01);
            float y1 = mpeg_f2_hi(y01);
            float y2 = mpeg_f2_lo(y23);
            float y3 = mpeg_f2_hi(y23);

            mpeg_f2_store(acc_b + o, mpeg_f2_lo(b01) + (z0 * w1 + y0 * w0), mpeg_f2_hi(b01) + (z1 * w1 + y1 * w0));
            mpeg_f2_store(acc_a + o, mpeg_f2_lo(a01) + (y0 * w1 - z0 * w0), mpeg_f2_hi(a01) + (y1 * w1 - z1 * w0));
            mpeg_f2_store(acc_b + o + 2u, mpeg_f2_lo(b23) + (z2 * w1 + y2 * w0), mpeg_f2_hi(b23) + (z3 * w1 + y3 * w0));
            mpeg_f2_store(acc_a + o + 2u, mpeg_f2_lo(a23) + (y2 * w1 - z2 * w0), mpeg_f2_hi(a23) + (y3 * w1 - z3 * w0));
        }
    }

    /* Scatter final 60 samples per channel to planar outputs (window was already pre-scaled). */
    MPEG_MUST_ITERATE(15, 15, 15)
    for (i = 0u; i < 15u; i++) {
        uint32_t o = 4u * i;
        mpeg_f2_t a01 = mpeg_f2_load(acc_a + o);
        mpeg_f2_t b01 = mpeg_f2_load(acc_b + o);
        mpeg_f2_t a23 = mpeg_f2_load(acc_a + o + 2u);
        mpeg_f2_t b23 = mpeg_f2_load(acc_b + o + 2u);

        out_l[15u - i] = mpeg_f2_lo(a01);
        out_r[15u - i] = mpeg_f2_hi(a01);
        out_l[17u + i] = mpeg_f2_lo(b01);
        out_r[17u + i] = mpeg_f2_hi(b01);
        out_l[47u - i] = mpeg_f2_lo(a23);
        out_r[47u - i] = mpeg_f2_hi(a23);
        out_l[49u + i] = mpeg_f2_lo(b23);
        out_r[49u + i] = mpeg_f2_hi(b23);
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_synth_granule_planar(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, uint32_t nch,
                                     float *restrict out_l, float *restrict out_r)
{
    uint32_t ch;
    uint32_t slot;
    const float *xl = scratch->grbuf[0];
    const float *xr = (nch == 2u) ? scratch->grbuf[1] : scratch->grbuf[0];
    float *tile_r = (out_r != NULL) ? out_r : (scratch->work + 128u);

    for (ch = 0u; ch < nch; ch++) {
        mp3_dct32(scratch->grbuf[ch], scratch->work);
    }

    MPEG_MUST_ITERATE(9, 9, 9)
    for (slot = 0u; slot < 18u; slot += 2u) {
        float *dst_r = (out_r != NULL) ? (out_r + slot * 32u) : tile_r;
        mp3_synth_two_slots(state->qmf_state, state->qmf_head, xl + slot, xr + slot, out_l + slot * 32u, dst_r,
                            scratch->work);
        state->qmf_head = (state->qmf_head + 2u) & 15u;
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_synth_granule_pcm24(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, uint32_t nch,
                                    uint8_t *restrict pcm_out)
{
    uint32_t ch;
    uint32_t slot;
    const float *xl = scratch->grbuf[0];
    const float *xr = (nch == 2u) ? scratch->grbuf[1] : scratch->grbuf[0];
    float *tile_l = scratch->work + 128u;
    float *tile_r = scratch->work + 192u;

    for (ch = 0u; ch < nch; ch++) {
        mp3_dct32(scratch->grbuf[ch], scratch->work);
    }

    MPEG_MUST_ITERATE(9, 9, 9)
    for (slot = 0u; slot < 18u; slot += 2u) {
        mp3_synth_two_slots(state->qmf_state, state->qmf_head, xl + slot, xr + slot, tile_l, tile_r, scratch->work);
        state->qmf_head = (state->qmf_head + 2u) & 15u;
        mpeg_pcm24_pack(pcm_out + slot * 32u * 6u, tile_l, tile_r, 64u);
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_save_reservoir(struct mpeg_mp3_state *state, const struct mp3_bs *bs, const uint8_t *maindata)
{
    uint32_t pos = (bs->pos + 7u) >> 3u;
    uint32_t limit_bytes = bs->limit >> 3u;
    uint32_t remains = (limit_bytes > pos) ? (limit_bytes - pos) : 0u;

    if (remains > MPEG_MP3_RESERVOIR_BYTES) {
        pos += remains - MPEG_MP3_RESERVOIR_BYTES;
        remains = MPEG_MP3_RESERVOIR_BYTES;
    }
    if (remains > 0u) {
        memcpy(state->reserv_buf, maindata + pos, remains);
    }
    state->reserv = remains;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static int mp3_restore_reservoir(struct mpeg_mp3_state *state, const struct mp3_bs *frame_bs,
                                 struct mpeg_mp3_scratch *scratch, uint32_t main_data_begin, struct mp3_bs *out_bs)
{
    uint32_t pos_bytes = frame_bs->pos >> 3u;
    uint32_t limit_bytes = frame_bs->limit >> 3u;
    uint32_t frame_bytes = (limit_bytes > pos_bytes) ? (limit_bytes - pos_bytes) : 0u;
    uint32_t bytes_have = mp3_min_u32(state->reserv, main_data_begin);
    uint32_t total;
    uint32_t g;

    if (frame_bytes > MPEG_MP3_MAX_PAYLOAD_BYTES) {
        frame_bytes = MPEG_MP3_MAX_PAYLOAD_BYTES;
    }
    if (bytes_have > 0u) {
        memcpy(scratch->maindata, state->reserv_buf + (state->reserv - bytes_have), bytes_have);
    }
    if (frame_bytes > 0u) {
        memcpy(scratch->maindata + bytes_have, frame_bs->buf + pos_bytes, frame_bytes);
    }
    total = bytes_have + frame_bytes;
    for (g = 0u; g < MPEG_MP3_MAINDATA_GUARD_BYTES; g++) {
        scratch->maindata[total + g] = 0u;
    }
    mp3_bs_init(out_bs, scratch->maindata, total);
    return (state->reserv >= main_data_begin) ? 1 : 0;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static void mp3_decode_granule(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, struct mp3_bs *bs,
                               const struct mp3_gr_info *gr_info, uint32_t nch)
{
    uint32_t ch;
    uint32_t rzero[2] = {0u, 0u};

    for (ch = 0u; ch < nch; ch++) {
        uint32_t layer3gr_limit = bs->pos + (uint32_t)gr_info[ch].part_23_length;
        mp3_decode_scalefactors(state->header, scratch->ist_pos[ch], bs, gr_info + ch, scratch->scf, ch);
        rzero[ch] = mp3_huffman(scratch->grbuf[ch], bs, gr_info + ch, scratch->scf, layer3gr_limit);
    }

    if (nch == 2u) {
        if (MP3_HDR_IS_I_STEREO(state->header)) {
            mp3_intensity_stereo(scratch->grbuf[0], scratch->grbuf[1], scratch->ist_pos[1], gr_info, state->header);
            rzero[1] = mp3_max_u32(rzero[0], rzero[1]);
        } else if (MP3_HDR_IS_MS_STEREO(state->header)) {
            uint32_t ms_len = mp3_max_u32(rzero[0], rzero[1]);
            mp3_midside_stereo(scratch->grbuf[0], scratch->grbuf[1], ms_len);
            rzero[0] = ms_len;
            rzero[1] = ms_len;
        }
    }

    for (ch = 0u; ch < nch; ch++) {
        const struct mp3_gr_info *gr = gr_info + ch;
        uint32_t aa_bands = 31u;
        uint32_t n_long_bands = (gr->mixed_block_flag != 0u ? 2u : 0u)
                                << (MP3_HDR_MY_SR(state->header) == 2u ? 1u : 0u);
        uint32_t active_bands;
        uint32_t out_bands;

        if (gr->n_short_sfb != 0u) {
            aa_bands = (n_long_bands > 0u) ? (n_long_bands - 1u) : 0u;
            mp3_reorder(scratch->grbuf[ch] + n_long_bands * 18u, scratch->work, gr->sfbtab + gr->n_long_sfb);
            active_bands = 32u;
        } else {
            active_bands = (rzero[ch] + 17u) / 18u;
            if (active_bands > 32u) {
                active_bands = 32u;
            }
        }

        if (aa_bands > 0u && active_bands > 0u) {
            uint32_t aa_run = mp3_min_u32(aa_bands, active_bands);
            mp3_antialias(scratch->grbuf[ch], aa_run);
            if (gr->n_short_sfb == 0u && active_bands < 32u) {
                active_bands += 1u;
            }
        }

        out_bands = mp3_imdct_gr(scratch->grbuf[ch], state->mdct_overlap[ch], (uint32_t)gr->block_type, n_long_bands,
                                 active_bands, (uint32_t)state->prev_active_bands[ch]);
        state->prev_active_bands[ch] = (uint8_t)active_bands;
        mp3_change_sign(scratch->grbuf[ch], out_bands);
    }
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static int mp3_match_frame(const uint8_t *hdr, uint32_t mp3_bytes, uint32_t frame_bytes)
{
    uint32_t i = 0u;
    uint32_t nmatch;

    for (nmatch = 0u; nmatch < MP3_MAX_SYNC_MATCHES; nmatch++) {
        uint32_t step = mp3_hdr_frame_bytes(hdr + i, frame_bytes) + MP3_HDR_PADDING(hdr + i);
        if (step < MP3_HDR_SIZE) {
            return 0;
        }
        i += step;
        if (i > mp3_bytes || mp3_bytes - i < MP3_HDR_SIZE) {
            return nmatch > 0u ? 1 : 0;
        }
        if (!mp3_hdr_compare(hdr, hdr + i)) {
            return 0;
        }
    }
    return 1;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static uint32_t mp3_find_frame(const uint8_t *mp3, uint32_t mp3_bytes, uint32_t *free_format_bytes,
                               uint32_t *ptr_frame_bytes)
{
    uint32_t i;

    if (mp3_bytes < MP3_HDR_SIZE) {
        *ptr_frame_bytes = 0u;
        return mp3_bytes;
    }

    for (i = 0u; i <= mp3_bytes - MP3_HDR_SIZE; i++, mp3++) {
        if (mp3_hdr_valid(mp3)) {
            const uint32_t avail = mp3_bytes - i;
            uint32_t frame_bytes = mp3_hdr_frame_bytes(mp3, *free_format_bytes);
            uint32_t frame_and_padding = frame_bytes + MP3_HDR_PADDING(mp3);

            if (frame_bytes == 0u) {
                uint32_t k;
                for (k = MP3_HDR_SIZE;
                     k < MPEG_MP3_MAX_PAYLOAD_BYTES && avail >= MP3_HDR_SIZE && k <= (avail - MP3_HDR_SIZE) / 2u; k++) {
                    if (mp3_hdr_compare(mp3, mp3 + k)) {
                        uint32_t fb = k - MP3_HDR_PADDING(mp3);
                        uint32_t nextfb = fb + MP3_HDR_PADDING(mp3 + k);
                        if (nextfb > avail - k || avail - k - nextfb < MP3_HDR_SIZE
                            || !mp3_hdr_compare(mp3, mp3 + k + nextfb)) {
                            continue;
                        }
                        frame_and_padding = k;
                        frame_bytes = fb;
                        *free_format_bytes = fb;
                        break;
                    }
                }
            }

            if ((frame_bytes != 0u && frame_and_padding <= avail && mp3_match_frame(mp3, avail, frame_bytes))
                || (i == 0u && frame_bytes != 0u && frame_and_padding == avail)) {
                *ptr_frame_bytes = frame_and_padding;
                return i;
            }
            *free_format_bytes = 0u;
        }
    }
    *ptr_frame_bytes = 0u;
    return mp3_bytes;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
void mpeg_mp3_init(struct mpeg_mp3_state *state)
{
    memset(state, 0, sizeof(*state));
    state->qmf_head = 15u;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
static uint32_t mp3_decode_common(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, const uint8_t *mp3,
                                  uint32_t mp3_bytes, float *left, float *right, uint8_t *pcm_out,
                                  struct mpeg_mp3_frame_info *info)
{
    struct mpeg_mp3_frame_info local_info;
    uint32_t offset = 0u;
    uint32_t frame_size = 0u;
    const uint8_t *hdr;
    struct mp3_bs frame_bs;
    struct mp3_bs main_bs;
    struct mp3_gr_info gr_info[4];
    int32_t main_data_begin;
    uint32_t samples;
    uint32_t nch;
    uint32_t igr;
    uint32_t ngr;
    int has_reservoir;

    if (info == NULL) {
        info = &local_info;
    }
    memset(info, 0, sizeof(*info));

    if (mp3 == NULL) {
        info->status = MPEG_MP3_NEED_DATA;
        return 0u;
    }

    if (mp3_bytes >= MP3_HDR_SIZE && state->header[0] == 0xffu && mp3_hdr_compare(state->header, mp3)) {
        frame_size = mp3_hdr_frame_bytes(mp3, state->free_format_bytes) + MP3_HDR_PADDING(mp3);
        if (frame_size < MP3_HDR_SIZE || frame_size > mp3_bytes) {
            frame_size = 0u;
        } else if (MP3_HDR_IS_FREE_FORMAT(mp3) && frame_size != mp3_bytes
                   && (mp3_bytes - frame_size < MP3_HDR_SIZE || !mp3_hdr_compare(mp3, mp3 + frame_size))) {
            frame_size = 0u;
        }
    }

    if (frame_size == 0u) {
        uint32_t free_fmt = 0u;

        offset = mp3_find_frame(mp3, mp3_bytes, &free_fmt, &frame_size);
        if (frame_size < MP3_HDR_SIZE || offset > mp3_bytes || frame_size > mp3_bytes - offset) {
            info->frame_bytes = offset;
            info->frame_offset = offset;
            info->status = MPEG_MP3_NEED_DATA;
            return 0u;
        }
        if (state->header[0] == 0xffu && mp3_hdr_compare(state->header, mp3 + offset)) {
            /* Resynced within the same locked stream: drop only the bit reservoir, keep QMF/IMDCT overlap. */
            state->reserv = 0u;
            state->free_format_bytes = free_fmt;
        } else {
            mpeg_mp3_init(state);
            state->free_format_bytes = free_fmt;
        }
    }

    hdr = mp3 + offset;
    memcpy(state->header, hdr, MP3_HDR_SIZE);

    samples = mp3_hdr_frame_samples(hdr);
    nch = MP3_HDR_IS_MONO(hdr) ? 1u : 2u;
    info->frame_bytes = offset + frame_size;
    info->frame_offset = offset;
    info->samples_per_channel = samples;
    info->channels = nch;
    info->sample_rate_hz = mp3_hdr_sample_rate_hz(hdr);
    info->bitrate_kbps = mp3_hdr_bitrate_kbps(hdr);
    info->status = MPEG_MP3_OK;

    if (left == NULL && pcm_out == NULL) {
        return samples;
    }

    mp3_bs_init(&frame_bs, hdr + MP3_HDR_SIZE, frame_size - MP3_HDR_SIZE);
    if (MP3_HDR_IS_CRC(hdr)) {
        (void)mp3_get_bits(&frame_bs, 16u);
    }

    main_data_begin = mp3_read_side_info(&frame_bs, gr_info, hdr);
    if (main_data_begin < 0 || frame_bs.pos > frame_bs.limit) {
        mpeg_mp3_init(state);
        info->status = MPEG_MP3_BAD_FRAME;
        if (pcm_out != NULL) {
            memset(pcm_out, 0, samples * 6u);
        } else {
            memset(left, 0, samples * sizeof(float));
            if (right != NULL) {
                memset(right, 0, samples * sizeof(float));
            }
        }
        return samples;
    }

    has_reservoir = mp3_restore_reservoir(state, &frame_bs, scratch, (uint32_t)main_data_begin, &main_bs);
    if (has_reservoir != 0) {
        /* Clear `ist_pos` before granule 0 so malformed stereo frames with mismatched channel
         * block types can never read uninitialized scratch bytes. */
        memset(scratch->ist_pos, 0, sizeof(scratch->ist_pos));
        ngr = MP3_HDR_IS_MPEG1(hdr) ? 2u : 1u;
        for (igr = 0u; igr < ngr; igr++) {
            mp3_decode_granule(state, scratch, &main_bs, gr_info + igr * nch, nch);
            if (pcm_out != NULL) {
                mp3_synth_granule_pcm24(state, scratch, nch, pcm_out + igr * 576u * 6u);
            } else {
                float *dst_r = (right != NULL) ? (right + igr * 576u) : NULL;
                mp3_synth_granule_planar(state, scratch, nch, left + igr * 576u, dst_r);
            }
        }
    } else {
        info->status = MPEG_MP3_LOST_FRAME;
        if (pcm_out != NULL) {
            memset(pcm_out, 0, samples * 6u);
        } else {
            memset(left, 0, samples * sizeof(float));
            if (right != NULL) {
                memset(right, 0, samples * sizeof(float));
            }
        }
    }

    mp3_save_reservoir(state, &main_bs, scratch->maindata);
    return samples;
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
uint32_t mpeg_mp3_decode_planar(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, const uint8_t *mp3,
                                uint32_t mp3_bytes, float *left, float *right, struct mpeg_mp3_frame_info *info)
{
    return mp3_decode_common(state, scratch, mp3, mp3_bytes, left, right, NULL, info);
}

MPEG_CODE_SECTION(MPEG_MP3_CODE_SECTION)
uint32_t mpeg_mp3_decode_pcm24(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch, const uint8_t *mp3,
                               uint32_t mp3_bytes, uint8_t *pcm_out, struct mpeg_mp3_frame_info *info)
{
    return mp3_decode_common(state, scratch, mp3, mp3_bytes, NULL, NULL, pcm_out, info);
}
