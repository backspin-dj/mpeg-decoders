/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Standalone C11 test suite exercising the MP3, AAC-LC, and pow43 APIs offline:
 * - pow43 table accuracy
 * - Real MP3 (128k, 320k, VBR, mono, MPEG-2.5 8 kHz) and AAC-LC ADTS (128k, 256k, mono) fixtures
 * - Bit-exact parity between planar float + reference packer and fused `pcm24` at all byte
 *   alignments (0..7) with canary guard bytes
 * - Mono channel duplication, `right == NULL` handling, probe mode, raw AU vs ADTS parity,
 *   CRC ADTS, garbage-prefixed resync, and scratch poisoning
 * - Malformed/truncated/unsupported frame rejection and regression tests
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aac.h"
#include "mp3.h"
#include "mpeg_platform.h"
#include "mpeg_pow43.h"
#include "test_fixtures.h"

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                            \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

static uint32_t ref_pack_sample24(float sample)
{
    float number = (sample == sample) ? sample : 0.0f;
    float under_most = (number < MPEG_PCM24_MOST) ? number : MPEG_PCM24_MOST;
    float clamped = (under_most > MPEG_PCM24_LEAST) ? under_most : MPEG_PCM24_LEAST;
    return (uint32_t)(int32_t)(clamped * MPEG_PCM24_SCALE) & MPEG_PCM24_MASK;
}

static void ref_pack_stereo24(uint8_t *dst, const float *left, const float *right, uint32_t frames)
{
    for (uint32_t f = 0u; f < frames; f++) {
        uint32_t l = ref_pack_sample24(left[f]);
        uint32_t r = ref_pack_sample24(right[f]);
        dst[f * 6u + 0u] = (uint8_t)l;
        dst[f * 6u + 1u] = (uint8_t)(l >> 8u);
        dst[f * 6u + 2u] = (uint8_t)(l >> 16u);
        dst[f * 6u + 3u] = (uint8_t)r;
        dst[f * 6u + 4u] = (uint8_t)(r >> 8u);
        dst[f * 6u + 5u] = (uint8_t)(r >> 16u);
    }
}

/* Bytes of guard canary before and after the packed output in the `guarded` test buffers. */
#define GUARD_BYTES 16u

/*
 * Checks that the fused `pcm24` output written at `guarded + GUARD_BYTES + align` equals the reference packing
 * of the planar floats, and that every guard byte around it still holds `fill`.
 */
static void check_pcm24_output(const uint8_t *guarded, size_t guarded_len, uint32_t align, const float *left,
                               const float *right, uint32_t samples, uint8_t fill)
{
    uint8_t ref_buf[MPEG_MP3_MAX_FRAME_SAMPLES * 6u];
    size_t tail_start = GUARD_BYTES + align + (size_t)samples * 6u;

    CHECK(samples <= MPEG_MP3_MAX_FRAME_SAMPLES);
    ref_pack_stereo24(ref_buf, left, right, samples);
    CHECK(memcmp(guarded + GUARD_BYTES + align, ref_buf, (size_t)samples * 6u) == 0);
    for (size_t g = 0u; g < GUARD_BYTES + align; g++) {
        CHECK(guarded[g] == fill);
    }
    for (size_t g = tail_start; g < guarded_len; g++) {
        CHECK(guarded[g] == fill);
    }
}

/* Accumulates the sum of squares and peak magnitude of both channels, asserting every sample is finite. */
static void accumulate_levels(const float *left, const float *right, uint32_t samples, double *sum_sq, double *peak)
{
    for (uint32_t i = 0u; i < samples; i++) {
        CHECK(isfinite(left[i]) && isfinite(right[i]));
        *sum_sq += (double)left[i] * (double)left[i] + (double)right[i] * (double)right[i];
        if (fabs((double)left[i]) > *peak) {
            *peak = fabs((double)left[i]);
        }
        if (fabs((double)right[i]) > *peak) {
            *peak = fabs((double)right[i]);
        }
    }
}

/* Regression guard on decoded waveform level: the expected values were recorded from this decoder. */
static void check_levels(const char *name, double sum_sq, double peak, uint32_t total_samples, double expect_rms,
                         double expect_peak)
{
    double rms = sqrt(sum_sq / (2.0 * (double)total_samples));

    if (fabs(rms - expect_rms) >= 1e-3 || fabs(peak - expect_peak) >= 1e-3) {
        fprintf(stderr, "FAIL %s: rms=%.4f (expected %.4f) peak=%.4f (expected %.4f)\n", name, rms, expect_rms, peak,
                expect_peak);
        exit(1);
    }
}

static void test_pow43(void)
{
    CHECK(mpeg_pow43(0u) == 0.0f);
    CHECK(mpeg_pow43(1u) == 1.0f);
    CHECK(fabsf(mpeg_pow43(8u) - 16.0f) < 1e-6f);
    CHECK(fabsf(mpeg_pow43(256u) - 1625.498657f) < 1e-3f);
    CHECK(fabsf(mpeg_pow43(1000u) - 10000.0f) < 1e-2f);

    float prev = 0.0f;
    for (uint32_t x = 1u; x <= MPEG_POW43_MAX_INPUT; x++) {
        float val = mpeg_pow43(x);
        double exact = pow((double)x, 4.0 / 3.0);
        double rel = fabs((double)val - exact) / exact;
        CHECK(val > prev);
        CHECK(rel < 2e-6);
        prev = val;
    }
}

static void verify_mp3_fixture(const char *name, const uint8_t *data, uint32_t len, uint32_t expect_frames,
                               uint32_t expect_sr, uint32_t expect_ch, double expect_rms, double expect_peak)
{
    static struct mpeg_mp3_state st_planar, st_pcm, st_poison, st_noright;
    static struct mpeg_mp3_scratch sc_planar, sc_pcm, sc_poison, sc_noright;
    float l_p[MPEG_MP3_MAX_FRAME_SAMPLES], r_p[MPEG_MP3_MAX_FRAME_SAMPLES];
    float l_q[MPEG_MP3_MAX_FRAME_SAMPLES], r_q[MPEG_MP3_MAX_FRAME_SAMPLES];
    float l_nr[MPEG_MP3_MAX_FRAME_SAMPLES];
    uint8_t guarded[GUARD_BYTES + 8u + MPEG_MP3_MAX_FRAME_SAMPLES * 6u + GUARD_BYTES];
    uint32_t pos = 0u;
    uint32_t frames = 0u;
    double sum_sq = 0.0;
    double peak = 0.0;
    uint32_t total_samples = 0u;

    /* Probe first frame without producing output. */
    {
        struct mpeg_mp3_frame_info probe;
        mpeg_mp3_init(&st_planar);
        uint32_t ps = mpeg_mp3_decode_planar(&st_planar, &sc_planar, data, len, NULL, NULL, &probe);
        CHECK(ps == ((expect_sr >= 32000u) ? 1152u : 576u));
        CHECK(probe.status == MPEG_MP3_OK);
        CHECK(probe.sample_rate_hz == expect_sr);
        CHECK(probe.channels == expect_ch);
        CHECK(probe.frame_bytes > 0u);
    }

    mpeg_mp3_init(&st_planar);
    mpeg_mp3_init(&st_pcm);
    mpeg_mp3_init(&st_poison);
    mpeg_mp3_init(&st_noright);

    while (pos < len) {
        struct mpeg_mp3_frame_info ip, ic, iq, inr;
        uint32_t align = frames & 7u;
        uint8_t *pcm_dst = guarded + GUARD_BYTES + align;
        uint32_t sp, sc, sq, snr;

        memset(&sc_planar, 0, sizeof(sc_planar));
        memset(&sc_poison, 0xa5, sizeof(sc_poison));
        memset(guarded, 0x5c, sizeof(guarded));

        sp = mpeg_mp3_decode_planar(&st_planar, &sc_planar, data + pos, len - pos, l_p, r_p, &ip);
        sc = mpeg_mp3_decode_pcm24(&st_pcm, &sc_pcm, data + pos, len - pos, pcm_dst, &ic);
        sq = mpeg_mp3_decode_planar(&st_poison, &sc_poison, data + pos, len - pos, l_q, r_q, &iq);
        snr = mpeg_mp3_decode_planar(&st_noright, &sc_noright, data + pos, len - pos, l_nr, NULL, &inr);

        CHECK(ip.frame_bytes == ic.frame_bytes);
        CHECK(ip.frame_bytes == iq.frame_bytes);
        CHECK(ip.frame_bytes == inr.frame_bytes);
        CHECK(sp == sc && sp == sq && sp == snr);

        if (ip.frame_bytes == 0u) {
            break;
        }
        pos += ip.frame_bytes;
        if (sp == 0u) {
            continue;
        }

        CHECK(ip.status == MPEG_MP3_OK);
        CHECK(ip.sample_rate_hz == expect_sr);
        CHECK(ip.channels == expect_ch);
        CHECK(memcmp(l_p, l_q, sp * sizeof(float)) == 0);
        CHECK(memcmp(r_p, r_q, sp * sizeof(float)) == 0);
        CHECK(memcmp(l_p, l_nr, sp * sizeof(float)) == 0);

        if (expect_ch == 1u) {
            CHECK(memcmp(l_p, r_p, sp * sizeof(float)) == 0);
        }

        check_pcm24_output(guarded, sizeof(guarded), align, l_p, r_p, sp, 0x5cu);
        accumulate_levels(l_p, r_p, sp, &sum_sq, &peak);
        total_samples += sp;
        frames++;
    }

    CHECK(frames == expect_frames);
    CHECK(total_samples > 0u);
    check_levels(name, sum_sq, peak, total_samples, expect_rms, expect_peak);

    /* Test all 8 byte alignments explicitly on the first frame as well. */
    for (uint32_t align = 0u; align < 8u; align++) {
        struct mpeg_mp3_frame_info ip, ic;
        uint8_t *pcm_dst = guarded + GUARD_BYTES + align;
        mpeg_mp3_init(&st_planar);
        mpeg_mp3_init(&st_pcm);
        memset(guarded, 0x33, sizeof(guarded));
        uint32_t sp = mpeg_mp3_decode_planar(&st_planar, &sc_planar, data, len, l_p, r_p, &ip);
        uint32_t sc = mpeg_mp3_decode_pcm24(&st_pcm, &sc_pcm, data, len, pcm_dst, &ic);
        CHECK(sp == sc && sp > 0u);
        check_pcm24_output(guarded, sizeof(guarded), align, l_p, r_p, sp, 0x33u);
    }
}

static void verify_aac_fixture(const char *name, const uint8_t *data, uint32_t len, uint32_t expect_frames,
                               uint32_t expect_sr, uint32_t expect_ch, uint32_t sr_index, double expect_rms,
                               double expect_peak)
{
    static struct mpeg_aac_state st_planar, st_pcm, st_raw, st_poison, st_noright;
    static struct mpeg_aac_scratch sc_planar, sc_pcm, sc_raw, sc_poison, sc_noright;
    float l_p[MPEG_AAC_FRAME_SAMPLES], r_p[MPEG_AAC_FRAME_SAMPLES];
    float l_raw[MPEG_AAC_FRAME_SAMPLES], r_raw[MPEG_AAC_FRAME_SAMPLES];
    float l_q[MPEG_AAC_FRAME_SAMPLES], r_q[MPEG_AAC_FRAME_SAMPLES];
    float l_nr[MPEG_AAC_FRAME_SAMPLES];
    uint8_t guarded[GUARD_BYTES + 8u + MPEG_AAC_FRAME_SAMPLES * 6u + GUARD_BYTES];
    uint32_t pos = 0u;
    uint32_t frames = 0u;
    double sum_sq = 0.0;
    double peak = 0.0;
    uint32_t total_samples = 0u;

    mpeg_aac_init(&st_planar);
    mpeg_aac_init(&st_pcm);
    mpeg_aac_init(&st_raw);
    mpeg_aac_init(&st_poison);
    mpeg_aac_init(&st_noright);

    while (pos < len) {
        struct mpeg_aac_frame_info ip, ic, ir, iq, inr;
        uint32_t align = frames & 7u;
        uint8_t *pcm_dst = guarded + GUARD_BYTES + align;
        uint32_t sp, sc, sr_n, sq, snr;

        memset(&sc_planar, 0, sizeof(sc_planar));
        memset(&sc_poison, 0xa5, sizeof(sc_poison));
        memset(guarded, 0x6d, sizeof(guarded));

        sp = mpeg_aac_decode_adts_planar(&st_planar, &sc_planar, data + pos, len - pos, l_p, r_p, &ip);
        sc = mpeg_aac_decode_adts_pcm24(&st_pcm, &sc_pcm, data + pos, len - pos, pcm_dst, &ic);
        sq = mpeg_aac_decode_adts_planar(&st_poison, &sc_poison, data + pos, len - pos, l_q, r_q, &iq);
        snr = mpeg_aac_decode_adts_planar(&st_noright, &sc_noright, data + pos, len - pos, l_nr, NULL, &inr);

        CHECK(ip.frame_bytes == ic.frame_bytes);
        CHECK(ip.frame_bytes == iq.frame_bytes);
        CHECK(ip.frame_bytes == inr.frame_bytes);
        CHECK(sp == sc && sp == sq && sp == snr);

        if (ip.frame_bytes == 0u) {
            break;
        }
        CHECK(sp == MPEG_AAC_FRAME_SAMPLES);
        CHECK(ip.status == MPEG_AAC_STATUS_OK);
        CHECK(ip.sample_rate_hz == expect_sr);
        CHECK(ip.channels == expect_ch);
        CHECK(ip.frame_offset == 0u);
        CHECK(ip.frame_bytes > 7u);

        /* Strip 7-byte ADTS header and verify raw AU decode matches bit-for-bit. */
        sr_n = mpeg_aac_decode_raw_planar(&st_raw, &sc_raw, data + pos + 7u, ip.frame_bytes - 7u, sr_index, l_raw,
                                          r_raw, &ir);
        CHECK(sr_n == MPEG_AAC_FRAME_SAMPLES);
        CHECK(ir.status == MPEG_AAC_STATUS_OK);
        CHECK(ir.channels == expect_ch);
        CHECK(ir.sample_rate_hz == expect_sr);
        CHECK(memcmp(l_p, l_raw, MPEG_AAC_FRAME_SAMPLES * sizeof(float)) == 0);
        CHECK(memcmp(r_p, r_raw, MPEG_AAC_FRAME_SAMPLES * sizeof(float)) == 0);
        CHECK(memcmp(l_p, l_q, MPEG_AAC_FRAME_SAMPLES * sizeof(float)) == 0);
        CHECK(memcmp(r_p, r_q, MPEG_AAC_FRAME_SAMPLES * sizeof(float)) == 0);
        CHECK(memcmp(l_p, l_nr, MPEG_AAC_FRAME_SAMPLES * sizeof(float)) == 0);

        if (expect_ch == 1u) {
            CHECK(memcmp(l_p, r_p, MPEG_AAC_FRAME_SAMPLES * sizeof(float)) == 0);
        }

        check_pcm24_output(guarded, sizeof(guarded), align, l_p, r_p, sp, 0x6du);
        accumulate_levels(l_p, r_p, sp, &sum_sq, &peak);
        pos += ip.frame_bytes;
        total_samples += sp;
        frames++;
    }

    CHECK(frames == expect_frames);
    CHECK(total_samples > 0u);
    check_levels(name, sum_sq, peak, total_samples, expect_rms, expect_peak);

    /* Test all 8 byte alignments explicitly on the first frame. */
    for (uint32_t align = 0u; align < 8u; align++) {
        struct mpeg_aac_frame_info ip, ic;
        uint8_t *pcm_dst = guarded + GUARD_BYTES + align;
        mpeg_aac_init(&st_planar);
        mpeg_aac_init(&st_pcm);
        memset(guarded, 0x44, sizeof(guarded));
        uint32_t sp = mpeg_aac_decode_adts_planar(&st_planar, &sc_planar, data, len, l_p, r_p, &ip);
        uint32_t sc = mpeg_aac_decode_adts_pcm24(&st_pcm, &sc_pcm, data, len, pcm_dst, &ic);
        CHECK(sp == sc && sp == MPEG_AAC_FRAME_SAMPLES);
        check_pcm24_output(guarded, sizeof(guarded), align, l_p, r_p, sp, 0x44u);
    }
}

static void test_adts_crc_and_resync(void)
{
    static struct mpeg_aac_state st_ref, st_mod;
    static struct mpeg_aac_scratch sc;
    float l_ref[MPEG_AAC_FRAME_SAMPLES], r_ref[MPEG_AAC_FRAME_SAMPLES];
    float l_mod[MPEG_AAC_FRAME_SAMPLES], r_mod[MPEG_AAC_FRAME_SAMPLES];
    struct mpeg_aac_frame_info info_ref, info_mod;
    uint8_t buf[sizeof(fixture_aac_stereo_44k_128) + 64u];
    uint32_t first_len;

    mpeg_aac_init(&st_ref);
    CHECK(mpeg_aac_decode_adts_planar(&st_ref, &sc, fixture_aac_stereo_44k_128,
                                      (uint32_t)sizeof(fixture_aac_stereo_44k_128), l_ref, r_ref, &info_ref)
          == MPEG_AAC_FRAME_SAMPLES);
    first_len = info_ref.frame_bytes;

    /* 1. Garbage prefix resync. */
    memset(buf, 0x13, 29u);
    buf[10] = 0xffu;
    buf[11] = 0xf1u; /* false sync byte pair */
    memcpy(buf + 29u, fixture_aac_stereo_44k_128, sizeof(fixture_aac_stereo_44k_128));
    mpeg_aac_init(&st_mod);
    CHECK(mpeg_aac_decode_adts_planar(&st_mod, &sc, buf, 29u + (uint32_t)sizeof(fixture_aac_stereo_44k_128), l_mod,
                                      r_mod, &info_mod)
          == MPEG_AAC_FRAME_SAMPLES);
    CHECK(info_mod.frame_offset == 29u);
    CHECK(info_mod.frame_bytes == 29u + first_len);
    CHECK(memcmp(l_ref, l_mod, sizeof(l_ref)) == 0);
    CHECK(memcmp(r_ref, r_mod, sizeof(r_ref)) == 0);

    /* 2. 9-byte CRC ADTS header (`protection_absent = 0`, frame_len += 2). */
    memcpy(buf, fixture_aac_stereo_44k_128, 7u);
    buf[1] &= 0xfeu; /* protection_absent = 0 */
    {
        uint32_t new_len = first_len + 2u;
        buf[3] = (uint8_t)((buf[3] & 0xfcu) | ((new_len >> 11u) & 3u));
        buf[4] = (uint8_t)((new_len >> 3u) & 0xffu);
        buf[5] = (uint8_t)((buf[5] & 0x1fu) | ((new_len & 7u) << 5u));
        buf[7] = 0xabu;
        buf[8] = 0xcdu;
        memcpy(buf + 9u, fixture_aac_stereo_44k_128 + 7u, first_len - 7u);
        mpeg_aac_init(&st_mod);
        CHECK(mpeg_aac_decode_adts_planar(&st_mod, &sc, buf, new_len, l_mod, r_mod, &info_mod)
              == MPEG_AAC_FRAME_SAMPLES);
        CHECK(info_mod.frame_bytes == new_len);
        CHECK(memcmp(l_ref, l_mod, sizeof(l_ref)) == 0);
        CHECK(memcmp(r_ref, r_mod, sizeof(r_ref)) == 0);
    }

    /* 3. Multi-block ADTS (`num_blocks > 0`) rejected as UNSUPPORTED. */
    memcpy(buf, fixture_aac_stereo_44k_128, first_len);
    buf[6] = (uint8_t)((buf[6] & 0xfcu) | 1u);
    mpeg_aac_init(&st_mod);
    CHECK(mpeg_aac_decode_adts_planar(&st_mod, &sc, buf, first_len, l_mod, r_mod, &info_mod) == 0u);
    CHECK(info_mod.status == MPEG_AAC_STATUS_UNSUPPORTED);

    /* 4. Non-LC ADTS profile (`profile = 0` = Main) rejected as UNSUPPORTED. */
    memcpy(buf, fixture_aac_stereo_44k_128, first_len);
    buf[2] = (uint8_t)(buf[2] & 0x3fu);
    mpeg_aac_init(&st_mod);
    CHECK(mpeg_aac_decode_adts_planar(&st_mod, &sc, buf, first_len, l_mod, r_mod, &info_mod) == 0u);
    CHECK(info_mod.status == MPEG_AAC_STATUS_UNSUPPORTED);
}

static void test_error_and_edge_cases(void)
{
    static struct mpeg_mp3_state mp3_st;
    static struct mpeg_mp3_scratch mp3_sc;
    static struct mpeg_aac_state aac_st;
    static struct mpeg_aac_scratch aac_sc;
    struct mpeg_mp3_frame_info mp3_info;
    struct mpeg_aac_frame_info aac_info;
    float l[MPEG_MP3_MAX_FRAME_SAMPLES], r[MPEG_MP3_MAX_FRAME_SAMPLES];
    uint8_t garbage[64];

    memset(garbage, 0x77, sizeof(garbage));

    /* MP3 empty & garbage -> NEED_DATA. */
    mpeg_mp3_init(&mp3_st);
    CHECK(mpeg_mp3_decode_planar(&mp3_st, &mp3_sc, garbage, 0u, l, r, &mp3_info) == 0u);
    CHECK(mp3_info.status == MPEG_MP3_NEED_DATA);
    CHECK(mpeg_mp3_decode_planar(&mp3_st, &mp3_sc, garbage, (uint32_t)sizeof(garbage), l, r, &mp3_info) == 0u);
    CHECK(mp3_info.status == MPEG_MP3_NEED_DATA);

    /* MP3 MPEG-1 private bits non-zero regression (must not leak into granule 0 scfsi). */
    {
        uint8_t copy[sizeof(fixture_mp3_stereo_44k_128)];
        float l_a[MPEG_MP3_MAX_FRAME_SAMPLES], r_a[MPEG_MP3_MAX_FRAME_SAMPLES];
        float l_b[MPEG_MP3_MAX_FRAME_SAMPLES], r_b[MPEG_MP3_MAX_FRAME_SAMPLES];
        struct mpeg_mp3_frame_info ia, ib;

        memcpy(copy, fixture_mp3_stereo_44k_128, sizeof(copy));
        /* Set private_bits (bits 9..11 of side info: byte 5 bits 6..4 for stereo MPEG-1). */
        copy[5] |= 0x70u;
        mpeg_mp3_init(&mp3_st);
        memset(&mp3_sc, 0xff, sizeof(mp3_sc));
        CHECK(mpeg_mp3_decode_planar(&mp3_st, &mp3_sc, fixture_mp3_stereo_44k_128,
                                     (uint32_t)sizeof(fixture_mp3_stereo_44k_128), l_a, r_a, &ia)
              == 1152u);
        mpeg_mp3_init(&mp3_st);
        memset(&mp3_sc, 0xff, sizeof(mp3_sc));
        CHECK(mpeg_mp3_decode_planar(&mp3_st, &mp3_sc, copy, (uint32_t)sizeof(copy), l_b, r_b, &ib) == 1152u);
        CHECK(memcmp(l_a, l_b, sizeof(l_a)) == 0);
        CHECK(memcmp(r_a, r_b, sizeof(r_a)) == 0);
    }

    /* AAC empty, truncated, bad sr_index, NULL left. */
    mpeg_aac_init(&aac_st);
    CHECK(mpeg_aac_decode_adts_planar(&aac_st, &aac_sc, garbage, 0u, l, r, &aac_info) == 0u);
    CHECK(aac_info.status == MPEG_AAC_STATUS_NEED_DATA);
    CHECK(mpeg_aac_decode_adts_planar(&aac_st, &aac_sc, fixture_aac_stereo_44k_128, 12u, l, r, &aac_info) == 0u);
    CHECK(aac_info.status == MPEG_AAC_STATUS_NEED_DATA);
    CHECK(mpeg_aac_decode_raw_planar(&aac_st, &aac_sc, garbage, 16u, 13u, l, r, &aac_info) == 0u);
    CHECK(aac_info.status == MPEG_AAC_STATUS_BAD_FRAME);
    CHECK(mpeg_aac_decode_raw_planar(&aac_st, &aac_sc, garbage, 0u, 4u, l, r, &aac_info) == 0u);
    CHECK(aac_info.status == MPEG_AAC_STATUS_BAD_FRAME);
    CHECK(mpeg_aac_decode_raw_planar(&aac_st, &aac_sc, garbage, 16u, 4u, NULL, r, &aac_info) == 0u);
    CHECK(aac_info.status == MPEG_AAC_STATUS_BAD_FRAME);
}

/*
 * Checks the public `MPEG_PCM24_*` macros and the `ref_pack_sample24` reference model built on them. The decoders'
 * own `pcm24` output is compared against that reference by the fixture tests, so a packer or scaling regression
 * fails there; this test only keeps the reference itself honest.
 */
static void test_pcm24_macros_and_reference_packer(void)
{
    CHECK(MPEG_PCM24_SCALE == (float)(1u << (23u - (uint32_t)MPEG_PCM24_HEADROOM_SHIFT)));
    CHECK(MPEG_PCM24_MOST * MPEG_PCM24_SCALE == (float)MPEG_PCM24_LARGEST);
    CHECK(MPEG_PCM24_LEAST == -(float)(1u << (uint32_t)MPEG_PCM24_HEADROOM_SHIFT));

    CHECK(ref_pack_sample24(0.0f / 0.0f) == 0u);
    CHECK(ref_pack_sample24(0.0f) == 0u);
    CHECK(ref_pack_sample24(10.0f) == MPEG_PCM24_LARGEST);
    CHECK(ref_pack_sample24(-10.0f) == 0x800000u);
    if (MPEG_PCM24_HEADROOM_SHIFT == 0u) {
        CHECK(ref_pack_sample24(1.0f) == 0x7fffffu);
        CHECK(ref_pack_sample24(-1.0f) == 0x800000u);
        CHECK(ref_pack_sample24(0.5f) == 0x400000u);
    } else if (MPEG_PCM24_HEADROOM_SHIFT == 1u) {
        CHECK(ref_pack_sample24(1.0f) == 0x400000u);
        CHECK(ref_pack_sample24(-1.0f) == 0xc00000u);
        CHECK(ref_pack_sample24(-2.0f) == 0x800000u);
    }
}

int main(void)
{
    test_pow43();
    test_pcm24_macros_and_reference_packer();

    verify_mp3_fixture("mp3_stereo_44k_128", fixture_mp3_stereo_44k_128, (uint32_t)sizeof(fixture_mp3_stereo_44k_128),
                       4u, 44100u, 2u, 0.2653, 0.7751);
    verify_mp3_fixture("mp3_stereo_44k_320", fixture_mp3_stereo_44k_320, (uint32_t)sizeof(fixture_mp3_stereo_44k_320),
                       4u, 44100u, 2u, 0.2508, 0.8174);
    verify_mp3_fixture("mp3_stereo_44k_vbr", fixture_mp3_stereo_44k_vbr, (uint32_t)sizeof(fixture_mp3_stereo_44k_vbr),
                       4u, 44100u, 2u, 0.2801, 0.8200);
    verify_mp3_fixture("mp3_mono_44k_64", fixture_mp3_mono_44k_64, (uint32_t)sizeof(fixture_mp3_mono_44k_64), 4u,
                       44100u, 1u, 0.3237, 0.8239);
    verify_mp3_fixture("mp3_mpeg25_8k_mono", fixture_mp3_mpeg25_8k_mono, (uint32_t)sizeof(fixture_mp3_mpeg25_8k_mono),
                       5u, 8000u, 1u, 0.2426, 0.8210);

    verify_aac_fixture("aac_stereo_44k_128", fixture_aac_stereo_44k_128, (uint32_t)sizeof(fixture_aac_stereo_44k_128),
                       5u, 44100u, 2u, 4u, 0.2666, 0.8278);
    verify_aac_fixture("aac_stereo_48k_256", fixture_aac_stereo_48k_256, (uint32_t)sizeof(fixture_aac_stereo_48k_256),
                       4u, 48000u, 2u, 3u, 0.2776, 0.8289);
    verify_aac_fixture("aac_mono_44k_64", fixture_aac_mono_44k_64, (uint32_t)sizeof(fixture_aac_mono_44k_64), 5u,
                       44100u, 1u, 4u, 0.3184, 0.8875);

    test_adts_crc_and_resync();
    test_error_and_edge_cases();

    printf("ALL C11 API TESTS PASSED (MPEG_PCM24_HEADROOM_SHIFT=%u)\n", (unsigned)MPEG_PCM24_HEADROOM_SHIFT);
    return 0;
}
