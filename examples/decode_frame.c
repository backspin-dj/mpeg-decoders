/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Minimal zero-heap-allocation C11 example demonstrating both MP3 and AAC-LC ADTS decoding
 * into planar float PCM and packed signed 24-bit little-endian stereo PCM.
 */
#include <stdint.h>
#include <stdio.h>

#include "aac.h"
#include "mp3.h"
#include "test_fixtures.h"

/* Caller-owned state and scratch buffers (static storage; zero heap allocations). */
static struct mpeg_mp3_state g_mp3_state;
static struct mpeg_mp3_scratch g_mp3_scratch;
static struct mpeg_aac_state g_aac_state;
static struct mpeg_aac_scratch g_aac_scratch;

static float g_left[MPEG_MP3_MAX_FRAME_SAMPLES];
static float g_right[MPEG_MP3_MAX_FRAME_SAMPLES];
static uint8_t g_pcm24[MPEG_MP3_MAX_FRAME_SAMPLES * 6u];

static float planar_peak(uint32_t samples)
{
    float peak = 0.0f;

    for (uint32_t i = 0u; i < samples; i++) {
        float left = (g_left[i] < 0.0f) ? -g_left[i] : g_left[i];
        float right = (g_right[i] < 0.0f) ? -g_right[i] : g_right[i];

        if (left > peak) {
            peak = left;
        }
        if (right > peak) {
            peak = right;
        }
    }

    return peak;
}

static void decode_mp3_example(const uint8_t *stream, uint32_t length)
{
    uint32_t offset = 0u;
    uint32_t frames = 0u;
    uint32_t total_samples = 0u;
    uint32_t sample_rate_hz = 0u;
    uint32_t channels = 0u;
    uint32_t bitrate_kbps = 0u;
    float peak = 0.0f;
    struct mpeg_mp3_frame_info info;

    mpeg_mp3_init(&g_mp3_state);

    while (offset < length) {
        uint32_t samples = mpeg_mp3_decode_planar(&g_mp3_state, &g_mp3_scratch, stream + offset, length - offset,
                                                  g_left, g_right, &info);

        if (info.frame_bytes == 0u) {
            break;
        }
        offset += info.frame_bytes;
        if (samples == 0u) {
            continue;
        }

        /* Keep the last decoded frame's stream info: a trailing partial frame reports none. */
        frames++;
        total_samples += samples;
        sample_rate_hz = info.sample_rate_hz;
        channels = info.channels;
        bitrate_kbps = info.bitrate_kbps;
        float frame_peak = planar_peak(samples);

        if (frame_peak > peak) {
            peak = frame_peak;
        }
    }

    printf("MP3 planar : %u frames, %u samples/ch, %u Hz, %u ch, %u kbps, peak=%.4f\n", frames, total_samples,
           sample_rate_hz, channels, bitrate_kbps, (double)peak);

    /* Decode the first frame directly into signed 24-bit little-endian stereo PCM. */
    mpeg_mp3_init(&g_mp3_state);
    (void)mpeg_mp3_decode_pcm24(&g_mp3_state, &g_mp3_scratch, stream, length, g_pcm24, &info);
    printf("MP3 pcm24  : status=%u, frame_bytes=%u, output_bytes=%u\n", info.status, info.frame_bytes,
           info.samples_per_channel * 6u);
}

static void decode_aac_example(const uint8_t *stream, uint32_t length)
{
    uint32_t offset = 0u;
    uint32_t frames = 0u;
    uint32_t total_samples = 0u;
    uint32_t sample_rate_hz = 0u;
    uint32_t channels = 0u;
    float peak = 0.0f;
    struct mpeg_aac_frame_info info;

    mpeg_aac_init(&g_aac_state);

    while (offset < length) {
        uint32_t samples = mpeg_aac_decode_adts_planar(&g_aac_state, &g_aac_scratch, stream + offset, length - offset,
                                                       g_left, g_right, &info);

        if (info.frame_bytes == 0u) {
            break;
        }
        offset += info.frame_bytes;
        if (samples == 0u) {
            continue;
        }

        frames++;
        total_samples += samples;
        sample_rate_hz = info.sample_rate_hz;
        channels = info.channels;
        float frame_peak = planar_peak(samples);

        if (frame_peak > peak) {
            peak = frame_peak;
        }
    }

    printf("AAC planar : %u frames, %u samples/ch, %u Hz, %u ch, peak=%.4f\n", frames, total_samples, sample_rate_hz,
           channels, (double)peak);

    /* Decode the first ADTS frame directly into signed 24-bit little-endian stereo PCM. */
    mpeg_aac_init(&g_aac_state);
    (void)mpeg_aac_decode_adts_pcm24(&g_aac_state, &g_aac_scratch, stream, length, g_pcm24, &info);
    printf("AAC pcm24  : status=%u, frame_bytes=%u, output_bytes=%u\n", info.status, info.frame_bytes,
           info.samples_per_channel * 6u);
}

int main(void)
{
    decode_mp3_example(fixture_mp3_stereo_44k_128, (uint32_t)sizeof(fixture_mp3_stereo_44k_128));
    decode_aac_example(fixture_aac_stereo_44k_128, (uint32_t)sizeof(fixture_aac_stereo_44k_128));
    return 0;
}
