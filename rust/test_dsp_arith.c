/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Host-only test helper that invokes `mpeg_mp3_decode_planar` and `mpeg_aac_decode_adts_planar`
 * under C674x binary32 arithmetic (round-toward-zero + denormals flushed to zero), restoring the
 * host FPU mode on return.
 */
#include <fenv.h>
#include <stdint.h>

#include "aac.h"
#include "mp3.h"

#if defined(__aarch64__)

#define MPEG_TEST_FLUSH_BITS (UINT64_C(1) << 24)

static uint64_t mpeg_test_read_fp_ctrl(void)
{
    uint64_t control;

    __asm__ volatile("mrs %0, fpcr" : "=r"(control));
    return control;
}

static void mpeg_test_write_fp_ctrl(uint64_t control)
{
    __asm__ volatile("msr fpcr, %0" : : "r"(control));
}

#elif defined(__x86_64__) || defined(__i386__)

#include <xmmintrin.h>

#define MPEG_TEST_FLUSH_BITS (UINT64_C(0x8040))

static uint64_t mpeg_test_read_fp_ctrl(void)
{
    return _mm_getcsr();
}

static void mpeg_test_write_fp_ctrl(uint64_t control)
{
    _mm_setcsr((unsigned int)control);
}

#else

#error "DSP arithmetic host test requires aarch64 or x86/x86_64"

#endif

struct mpeg_test_fp_state {
    uint64_t control;
    int rounding;
};

/* Switches to round-toward-zero with flush-to-zero; returns 0 (leaving the FPU mode untouched) on failure. */
static uint32_t mpeg_test_enter_dsp_arithmetic(struct mpeg_test_fp_state *saved)
{
    saved->control = mpeg_test_read_fp_ctrl();
    saved->rounding = fegetround();
    if (saved->rounding < 0 || fesetround(FE_TOWARDZERO) != 0) {
        return 0u;
    }

    mpeg_test_write_fp_ctrl(mpeg_test_read_fp_ctrl() | MPEG_TEST_FLUSH_BITS);
    return 1u;
}

static void mpeg_test_leave_dsp_arithmetic(const struct mpeg_test_fp_state *saved)
{
    /* Restore x87 rounding mode (on x86/x86_64) before restoring the full SIMD/FP control register. */
    (void)fesetround(saved->rounding);
    mpeg_test_write_fp_ctrl(saved->control);
}

uint32_t mpeg_mp3_decode_planar_in_dsp_arithmetic(struct mpeg_mp3_state *state, struct mpeg_mp3_scratch *scratch,
                                                  const uint8_t *src, uint32_t src_bytes, float *out_l, float *out_r,
                                                  struct mpeg_mp3_frame_info *info)
{
    struct mpeg_test_fp_state saved;

    if (mpeg_test_enter_dsp_arithmetic(&saved) == 0u) {
        return 0u;
    }

    (void)mpeg_mp3_decode_planar(state, scratch, src, src_bytes, out_l, out_r, info);
    mpeg_test_leave_dsp_arithmetic(&saved);
    return 1u;
}

uint32_t mpeg_aac_decode_adts_planar_in_dsp_arithmetic(struct mpeg_aac_state *state, struct mpeg_aac_scratch *scratch,
                                                       const uint8_t *src, uint32_t src_bytes, float *out_l,
                                                       float *out_r, struct mpeg_aac_frame_info *info)
{
    struct mpeg_test_fp_state saved;

    if (mpeg_test_enter_dsp_arithmetic(&saved) == 0u) {
        return 0u;
    }

    (void)mpeg_aac_decode_adts_planar(state, scratch, src, src_bytes, out_l, out_r, info);
    mpeg_test_leave_dsp_arithmetic(&saved);
    return 1u;
}
