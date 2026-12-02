/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * ASan + UBSan fuzzer for the MP3 decoder (mpeg_mp3_decode_planar and mpeg_mp3_decode_pcm24).
 *
 * Supports both libFuzzer (`LLVMFuzzerTestOneInput`) and standalone mutational fuzzing
 * (`-DFUZZ_STANDALONE`).
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "fuzz_common.h"
#include "mp3.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    static struct mpeg_mp3_state st_planar;
    static struct mpeg_mp3_state st_pcm;
    static struct mpeg_mp3_state st_alt;
    static struct mpeg_mp3_scratch scratch;

    enum {
        CANARY = 16u,
        MAX_BYTES = 16384u,
        MAX_FRAMES = 4u
    };

    MPEG_ALIGNED(8) uint8_t out_l_buf[CANARY + MPEG_MP3_MAX_FRAME_SAMPLES * sizeof(float) + CANARY];
    MPEG_ALIGNED(8) uint8_t out_r_buf[CANARY + MPEG_MP3_MAX_FRAME_SAMPLES * sizeof(float) + CANARY];
    uint8_t pcm_buf[CANARY + 8u + MPEG_MP3_MAX_FRAME_SAMPLES * 6u + CANARY];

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

    mpeg_mp3_init(&st_planar);
    mpeg_mp3_init(&st_pcm);
    mpeg_mp3_init(&st_alt);

    uint32_t pos = 0u;
    for (uint32_t frame = 0u; frame < MAX_FRAMES && pos <= total; frame++) {
        const uint8_t *cur = (pos < total) ? (data + pos) : data;
        uint32_t rem = total - pos;
        struct mpeg_mp3_frame_info ip;
        struct mpeg_mp3_frame_info ic;

        memset(&scratch, 0xA5, sizeof(scratch));
        uint32_t sp = mpeg_mp3_decode_planar(&st_planar, &scratch, cur, rem, out_l, out_r, &ip);

        check_canary(out_l_buf, CANARY, 0x5Au);
        check_canary(out_l_buf + CANARY + MPEG_MP3_MAX_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);
        check_canary(out_r_buf, CANARY, 0x5Au);
        check_canary(out_r_buf + CANARY + MPEG_MP3_MAX_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);

        if (sp > MPEG_MP3_MAX_FRAME_SAMPLES || ip.frame_bytes > rem) {
            abort();
        }
        if (sp > 0u) {
            if ((ip.status != MPEG_MP3_OK && ip.status != MPEG_MP3_LOST_FRAME && ip.status != MPEG_MP3_BAD_FRAME)
                || ip.frame_bytes == 0u) {
                abort();
            }
            if (ip.channels != 1u && ip.channels != 2u) {
                abort();
            }
            if (ip.sample_rate_hz < 8000u || ip.sample_rate_hz > 48000u) {
                abort();
            }
        } else if (ip.status != MPEG_MP3_NEED_DATA) {
            abort();
        }

        /* Verify pcm24 parity and byte-exact write bounds at arbitrary alignment 0..7. */
        memset(pcm_buf, 0x5Au, sizeof(pcm_buf));
        memset(&scratch, 0xA5, sizeof(scratch));
        uint32_t sc = mpeg_mp3_decode_pcm24(&st_pcm, &scratch, cur, rem, pcm_buf + CANARY + align, &ic);

        if (sc != sp || ic.status != ip.status || ic.frame_bytes != ip.frame_bytes || ic.channels != ip.channels
            || ic.sample_rate_hz != ip.sample_rate_hz) {
            abort();
        }
        check_canary(pcm_buf, CANARY + align, 0x5Au);
        check_canary(pcm_buf + CANARY + align + (size_t)sc * 6u,
                     sizeof(pcm_buf) - (CANARY + align + (size_t)sc * 6u), 0x5Au);

        /* Exercise auxiliary API modes on the same frame sequence. */
        memset(&scratch, 0xA5, sizeof(scratch));
        if (mode == 0u) {
            struct mpeg_mp3_frame_info ia;
            uint32_t sa = mpeg_mp3_decode_planar(&st_alt, &scratch, cur, rem, out_l, NULL, &ia);
            if (sa != sp || ia.status != ip.status || ia.frame_bytes != ip.frame_bytes) {
                abort();
            }
            check_canary(out_l_buf, CANARY, 0x5Au);
            check_canary(out_l_buf + CANARY + MPEG_MP3_MAX_FRAME_SAMPLES * sizeof(float), CANARY, 0x5Au);
        } else if (mode == 1u) {
            struct mpeg_mp3_frame_info ia;
            uint32_t sa = mpeg_mp3_decode_planar(&st_alt, &scratch, cur, rem, NULL, NULL, &ia);
            if (sa > MPEG_MP3_MAX_FRAME_SAMPLES || ia.frame_bytes > rem) {
                abort();
            }
        } else if (mode == 2u) {
            uint32_t sa = mpeg_mp3_decode_planar(&st_alt, &scratch, cur, rem, out_l, out_r, NULL);
            if (sa != sp) {
                abort();
            }
        } else {
            uint32_t sa = mpeg_mp3_decode_pcm24(&st_alt, &scratch, cur, rem, pcm_buf + CANARY + align, NULL);
            if (sa != sp) {
                abort();
            }
        }

        if (ip.frame_bytes == 0u || pos + ip.frame_bytes > total) {
            break;
        }
        pos += ip.frame_bytes;
    }

    /* Streaming boundary fuzz: feed input split into two chunks on a fresh state. */
    if (total >= 2u && mode == 3u) {
        uint32_t split = 1u + ((h >> 8u) % (total - 1u));
        struct mpeg_mp3_frame_info info;
        mpeg_mp3_init(&st_alt);
        memset(&scratch, 0xA5, sizeof(scratch));
        (void)mpeg_mp3_decode_planar(&st_alt, &scratch, data, split, out_l, out_r, &info);
        memset(&scratch, 0xA5, sizeof(scratch));
        (void)mpeg_mp3_decode_planar(&st_alt, &scratch, data + split, total - split, out_l, out_r, &info);
    }

    return 0;
}

#ifdef FUZZ_STANDALONE
#include "test_fixtures.h"

/* Frequently injects an MP3 sync word near the start of a pure-random buffer. */
static void craft_mp3_header(uint8_t *work, size_t len)
{
    if (len >= 4u && rng_u32(2u) == 0u) {
        size_t off = rng_u32((uint32_t)(len - 3u));
        if (off > 16u) {
            off &= 15u;
        }
        work[off] = 0xFFu;
        work[off + 1u] = (uint8_t)(0xE0u | (rng_u32(32u) & 0x1Fu));
    }
}

int main(int argc, char **argv)
{
    /* Crafted edge-case seeds: sync headers, MPEG-2.5 8kHz, CRC, free-format, invalid headers, ID3v2. */
    static const uint8_t seed_empty[1] = { 0x00u };
    static const uint8_t seed_sync_only[4] = { 0xFFu, 0xFBu, 0x90u, 0x00u };
    static const uint8_t seed_crc_hdr[8] = { 0xFFu, 0xFAu, 0x90u, 0x00u, 0x12u, 0x34u, 0x00u, 0x00u };
    static const uint8_t seed_freefmt[16] = { 0xFFu, 0xFBu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
                                              0xFFu, 0xFBu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u };
    static const uint8_t seed_mpeg25_mixed[48] = { 0xFFu, 0xE3u, 0x18u, 0xC0u, 0x00u, 0x00u, 0xFFu, 0xFFu,
                                                   0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu };
    static const uint8_t seed_all_ff[64] = {
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu
    };
    static const uint8_t seed_id3[24] = { 'I', 'D', '3', 3, 0, 0, 0, 0, 0, 10, 0xFFu, 0xFBu, 0x90u, 0x00u };

    const struct seed_entry seeds[] = {
        { fixture_mp3_stereo_44k_128, sizeof(fixture_mp3_stereo_44k_128) },
        { fixture_mp3_stereo_44k_128, 418u },
        { fixture_mp3_stereo_44k_320, sizeof(fixture_mp3_stereo_44k_320) },
        { fixture_mp3_stereo_44k_320, 1045u },
        { fixture_mp3_stereo_44k_vbr, sizeof(fixture_mp3_stereo_44k_vbr) },
        { fixture_mp3_mono_44k_64, sizeof(fixture_mp3_mono_44k_64) },
        { fixture_mp3_mono_44k_64, 209u },
        { fixture_mp3_mpeg25_8k_mono, sizeof(fixture_mp3_mpeg25_8k_mono) },
        { fixture_mp3_mpeg25_8k_mono, 144u },
        { fixture_aac_stereo_44k_128, sizeof(fixture_aac_stereo_44k_128) },
        { fixture_aac_stereo_48k_256, sizeof(fixture_aac_stereo_48k_256) },
        { fixture_aac_mono_44k_64, sizeof(fixture_aac_mono_44k_64) },
        { seed_empty, sizeof(seed_empty) },
        { seed_sync_only, sizeof(seed_sync_only) },
        { seed_crc_hdr, sizeof(seed_crc_hdr) },
        { seed_freefmt, sizeof(seed_freefmt) },
        { seed_mpeg25_mixed, sizeof(seed_mpeg25_mixed) },
        { seed_all_ff, sizeof(seed_all_ff) },
        { seed_id3, sizeof(seed_id3) },
    };

    const struct fuzz_config cfg = { "fuzz_mp3", 0xD1B54A32D192ED03ull, { 65u, 600u, 2048u }, 44u, 0xE0u,
                                     craft_mp3_header };

    return fuzz_standalone_main(argc, argv, &cfg, seeds, sizeof(seeds) / sizeof(seeds[0]));
}
#endif
