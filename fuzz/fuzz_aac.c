/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * ASan + UBSan fuzzer for the AAC-LC decoder (mpeg_aac_decode_adts_planar,
 * mpeg_aac_decode_adts_pcm24, and mpeg_aac_decode_raw_planar).
 *
 * Supports both libFuzzer (`LLVMFuzzerTestOneInput`) and standalone mutational fuzzing
 * (`-DFUZZ_STANDALONE`).
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "aac.h"
#include "fuzz_common.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    static struct mpeg_aac_state st_adts;
    static struct mpeg_aac_state st_pcm;
    static struct mpeg_aac_state st_raw;
    static struct mpeg_aac_state st_alt;
    static struct mpeg_aac_scratch scratch;

    enum {
        CANARY = 16u,
        MAX_BYTES = 16384u,
        MAX_FRAMES = 4u
    };

    MPEG_ALIGNED(8) uint8_t out_l_buf[CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float) + CANARY];
    MPEG_ALIGNED(8) uint8_t out_r_buf[CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float) + CANARY];
    uint8_t pcm_buf[CANARY + 8u + MPEG_AAC_FRAME_SAMPLES * 6u + CANARY];

    if (size > MAX_BYTES) {
        size = MAX_BYTES;
    }

    uint32_t h = hash_input(data, size);
    uint32_t align = h & 7u;
    uint32_t mode = (h >> 3u) & 3u;
    uint32_t total = (uint32_t)size;

    memset(out_l_buf, 0x5Au, sizeof(out_l_buf));
    memset(out_r_buf, 0x5Au, sizeof(out_r_buf));
    memset(pcm_buf, 0x5Au, sizeof(pcm_buf));

    /* The buffers are 8-byte aligned and CANARY is a multiple of 8, so these casts stay aligned. */
    float *out_l = (float *)(void *)(out_l_buf + CANARY);
    float *out_r = (float *)(void *)(out_r_buf + CANARY);

    mpeg_aac_init(&st_adts);
    mpeg_aac_init(&st_pcm);
    mpeg_aac_init(&st_raw);
    mpeg_aac_init(&st_alt);

    /* 1. Exercise ADTS planar + ADTS pcm24 parity across up to MAX_FRAMES frames. */
    uint32_t pos = 0u;
    for (uint32_t frame = 0u; frame < MAX_FRAMES && pos <= total; frame++) {
        const uint8_t *cur = (pos < total) ? (data + pos) : data;
        uint32_t rem = total - pos;
        struct mpeg_aac_frame_info ip;
        struct mpeg_aac_frame_info ic;

        memset(&scratch, 0xA5, sizeof(scratch));
        uint32_t sp = mpeg_aac_decode_adts_planar(&st_adts, &scratch, cur, rem, out_l, out_r, &ip);

        check_canary(out_l_buf, CANARY, 0x5Au);
        check_canary(out_l_buf + CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);
        check_canary(out_r_buf, CANARY, 0x5Au);
        check_canary(out_r_buf + CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);

        if ((sp != 0u && sp != MPEG_AAC_FRAME_SAMPLES) || ip.frame_bytes > rem) {
            abort();
        }
        if (sp == MPEG_AAC_FRAME_SAMPLES) {
            if (ip.status != MPEG_AAC_STATUS_OK || ip.frame_bytes < 7u) {
                abort();
            }
            if (ip.channels != 1u && ip.channels != 2u) {
                abort();
            }
            if (ip.sample_rate_hz < 7350u || ip.sample_rate_hz > 96000u) {
                abort();
            }
        }

        memset(pcm_buf, 0x5Au, sizeof(pcm_buf));
        memset(&scratch, 0xA5, sizeof(scratch));
        uint32_t sc = mpeg_aac_decode_adts_pcm24(&st_pcm, &scratch, cur, rem, pcm_buf + CANARY + align, &ic);

        if (sc != sp || ic.status != ip.status || ic.frame_bytes != ip.frame_bytes || ic.channels != ip.channels
            || ic.sample_rate_hz != ip.sample_rate_hz) {
            abort();
        }
        check_canary(pcm_buf, CANARY + align, 0x5Au);
        check_canary(pcm_buf + CANARY + align + (size_t)sc * 6u,
                     sizeof(pcm_buf) - (CANARY + align + (size_t)sc * 6u), 0x5Au);

        /* Exercise auxiliary ADTS API variants. */
        memset(&scratch, 0xA5, sizeof(scratch));
        if (mode == 0u) {
            struct mpeg_aac_frame_info ia;
            uint32_t sa = mpeg_aac_decode_adts_planar(&st_alt, &scratch, cur, rem, out_l, NULL, &ia);
            if (sa != sp || ia.status != ip.status || ia.frame_bytes != ip.frame_bytes) {
                abort();
            }
            check_canary(out_l_buf, CANARY, 0x5Au);
            check_canary(out_l_buf + CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);
        } else if (mode == 1u) {
            struct mpeg_aac_frame_info ia;
            uint32_t sa = mpeg_aac_decode_adts_planar(&st_alt, &scratch, cur, rem, NULL, NULL, &ia);
            if (sa != 0u || ia.frame_bytes > rem) {
                abort();
            }
        } else if (mode == 2u) {
            uint32_t sa = mpeg_aac_decode_adts_planar(&st_alt, &scratch, cur, rem, out_l, out_r, NULL);
            if (sa != sp) {
                abort();
            }
        } else {
            uint32_t sa = mpeg_aac_decode_adts_pcm24(&st_alt, &scratch, cur, rem, pcm_buf + CANARY + align, NULL);
            if (sa != sp) {
                abort();
            }
        }

        if (ip.frame_bytes == 0u || pos + ip.frame_bytes > total) {
            break;
        }
        pos += ip.frame_bytes;
    }

    /* 2. Exercise raw AU decode directly on input bytes with varied sr_index (0..15). */
    {
        uint32_t sr_idx = (h >> 5u) & 15u;
        struct mpeg_aac_frame_info ir;
        memset(&scratch, 0xA5, sizeof(scratch));
        float *rl = (mode == 1u) ? NULL : out_l;
        float *rr = (mode == 0u || mode == 1u) ? NULL : out_r;
        struct mpeg_aac_frame_info *info_ptr = (mode == 2u) ? NULL : &ir;
        uint32_t sr = mpeg_aac_decode_raw_planar(&st_raw, &scratch, data, total, sr_idx, rl, rr, info_ptr);
        if (sr != 0u && sr != MPEG_AAC_FRAME_SAMPLES) {
            abort();
        }
        check_canary(out_l_buf, CANARY, 0x5Au);
        check_canary(out_l_buf + CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);
        check_canary(out_r_buf, CANARY, 0x5Au);
        check_canary(out_r_buf + CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);

        /* Also feed stripped ADTS payload to raw AU decoder when ADTS sync is present. */
        if (total >= 8u && data[0] == 0xFFu && (data[1] & 0xF0u) == 0xF0u) {
            uint32_t hdr = (data[1] & 1u) ? 7u : 9u;
            if (total > hdr) {
                uint32_t adts_sr = (uint32_t)((data[2] >> 2u) & 0x0Fu);
                memset(&scratch, 0xA5, sizeof(scratch));
                sr = mpeg_aac_decode_raw_planar(&st_raw, &scratch, data + hdr, total - hdr, adts_sr, out_l, out_r, &ir);
                if (sr != 0u && sr != MPEG_AAC_FRAME_SAMPLES) {
                    abort();
                }
                check_canary(out_l_buf, CANARY, 0x5Au);
                check_canary(out_l_buf + CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);
                check_canary(out_r_buf, CANARY, 0x5Au);
                check_canary(out_r_buf + CANARY + MPEG_AAC_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);
            }
        }
    }

    /* 3. Streaming overlap-add fuzz: split input into two chunks reusing state. */
    if (total >= 2u && mode == 3u) {
        uint32_t split = 1u + ((h >> 9u) % (total - 1u));
        struct mpeg_aac_frame_info info;
        mpeg_aac_init(&st_alt);
        memset(&scratch, 0xA5, sizeof(scratch));
        (void)mpeg_aac_decode_raw_planar(&st_alt, &scratch, data, split, (h >> 13u) % 13u, out_l, out_r, &info);
        memset(&scratch, 0xA5, sizeof(scratch));
        (void)mpeg_aac_decode_raw_planar(&st_alt, &scratch, data + split, total - split, (h >> 17u) % 13u, out_l, out_r,
                                         &info);
    }

    return 0;
}

#ifdef FUZZ_STANDALONE
#include "test_fixtures.h"

/* Frequently crafts a valid ADTS sync word with a plausible frame length. */
static void craft_adts_header(uint8_t *work, size_t len)
{
    if (len >= 7u && rng_u32(2u) == 0u) {
        work[0] = 0xFFu;
        work[1] = (uint8_t)(0xF0u | (rng_u32(16u) & 0x0Fu));
        work[2] = (uint8_t)(0x40u | (rng_u32(16u) << 2u));
        work[3] = (uint8_t)((work[3] & 0xFCu) | ((len >> 11u) & 3u));
        work[4] = (uint8_t)((len >> 3u) & 0xFFu);
        work[5] = (uint8_t)(((len & 7u) << 5u) | 0x1Fu);
        work[6] = 0xFCu;
    }
}

int main(int argc, char **argv)
{
    /* Crafted edge-case seeds: CRC ADTS, multiblock ADTS, non-LC profile, raw SCE/CPE/FIL/DSE/PCE/END. */
    static const uint8_t seed_empty[1] = { 0x00u };
    static const uint8_t seed_adts_min[7] = { 0xFFu, 0xF1u, 0x50u, 0x80u, 0x00u, 0xFFu, 0xFCu };
    static const uint8_t seed_adts_crc[10] = { 0xFFu, 0xF0u, 0x50u, 0x80u, 0x01u, 0x40u, 0xFCu, 0xAAu, 0xBBu, 0xE0u };
    static const uint8_t seed_adts_multiblk[8] = { 0xFFu, 0xF1u, 0x50u, 0x80u, 0x01u, 0x1Fu, 0xFDu, 0xE0u };
    static const uint8_t seed_adts_main[8] = { 0xFFu, 0xF1u, 0x10u, 0x80u, 0x01u, 0x1Fu, 0xFCu, 0xE0u };
    static const uint8_t seed_raw_end[2] = { 0xE0u, 0x00u };
    static const uint8_t seed_raw_sce[16] = { 0x00u, 0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u, 0x70u,
                                              0x80u, 0x90u, 0xA0u, 0xB0u, 0xC0u, 0xD0u, 0xE0u, 0x00u };
    static const uint8_t seed_raw_cpe[24] = { 0x21u, 0x10u, 0x55u, 0xAAu, 0xFFu, 0x0Fu, 0xF0u, 0x33u,
                                              0xCCu, 0x12u, 0x34u, 0x56u, 0x78u, 0x9Au, 0xBCu, 0xDEu,
                                              0x01u, 0x02u, 0x03u, 0x04u, 0x05u, 0x06u, 0xE0u, 0x00u };
    static const uint8_t seed_raw_fil_dse[16] = { 0xC1u, 0x00u, 0x80u, 0x11u, 0x22u, 0x33u, 0xE0u, 0x00u,
                                                  0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu };
    static const uint8_t seed_raw_pce[16] = { 0xA0u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                                              0xE0u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u };
    static const uint8_t seed_all_ff[64] = {
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu
    };

    /* Single-frame and raw-AU slices of the valid AAC fixtures. */
    const uint32_t f1_len = (((uint32_t)fixture_aac_stereo_44k_128[3] & 3u) << 11u)
                            | ((uint32_t)fixture_aac_stereo_44k_128[4] << 3u)
                            | ((uint32_t)fixture_aac_stereo_44k_128[5] >> 5u);
    const uint32_t f2_len = (((uint32_t)fixture_aac_stereo_48k_256[3] & 3u) << 11u)
                            | ((uint32_t)fixture_aac_stereo_48k_256[4] << 3u)
                            | ((uint32_t)fixture_aac_stereo_48k_256[5] >> 5u);
    const uint32_t f3_len = (((uint32_t)fixture_aac_mono_44k_64[3] & 3u) << 11u)
                            | ((uint32_t)fixture_aac_mono_44k_64[4] << 3u)
                            | ((uint32_t)fixture_aac_mono_44k_64[5] >> 5u);

    const struct seed_entry seeds[] = {
        { fixture_aac_stereo_44k_128, sizeof(fixture_aac_stereo_44k_128) },
        { fixture_aac_stereo_44k_128, f1_len },
        { fixture_aac_stereo_44k_128 + 7u, f1_len - 7u },
        { fixture_aac_stereo_48k_256, sizeof(fixture_aac_stereo_48k_256) },
        { fixture_aac_stereo_48k_256, f2_len },
        { fixture_aac_stereo_48k_256 + 7u, f2_len - 7u },
        { fixture_aac_mono_44k_64, sizeof(fixture_aac_mono_44k_64) },
        { fixture_aac_mono_44k_64, f3_len },
        { fixture_aac_mono_44k_64 + 7u, f3_len - 7u },
        { fixture_mp3_stereo_44k_128, sizeof(fixture_mp3_stereo_44k_128) },
        { fixture_mp3_stereo_44k_320, sizeof(fixture_mp3_stereo_44k_320) },
        { fixture_mp3_stereo_44k_vbr, sizeof(fixture_mp3_stereo_44k_vbr) },
        { fixture_mp3_mono_44k_64, sizeof(fixture_mp3_mono_44k_64) },
        { fixture_mp3_mpeg25_8k_mono, sizeof(fixture_mp3_mpeg25_8k_mono) },
        { seed_empty, sizeof(seed_empty) },
        { seed_adts_min, sizeof(seed_adts_min) },
        { seed_adts_crc, sizeof(seed_adts_crc) },
        { seed_adts_multiblk, sizeof(seed_adts_multiblk) },
        { seed_adts_main, sizeof(seed_adts_main) },
        { seed_raw_end, sizeof(seed_raw_end) },
        { seed_raw_sce, sizeof(seed_raw_sce) },
        { seed_raw_cpe, sizeof(seed_raw_cpe) },
        { seed_raw_fil_dse, sizeof(seed_raw_fil_dse) },
        { seed_raw_pce, sizeof(seed_raw_pce) },
        { seed_all_ff, sizeof(seed_all_ff) },
    };

    const struct fuzz_config cfg = { "fuzz_aac", 0x9E3779B97F4A7C15ull, { 65u, 512u, 1536u }, 32u, 0xF0u,
                                     craft_adts_header };

    return fuzz_standalone_main(argc, argv, &cfg, seeds, sizeof(seeds) / sizeof(seeds[0]));
}
#endif
