/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Thin compiler/architecture seam for portable C11 MPEG audio decoders (MP3 Layer III and AAC-LC).
 * Compiles cleanly under strict ISO C11 (`clang`/`gcc` `-std=c11 -Wall -Wextra -Wpedantic -Werror`,
 * MSVC, or embedded toolchains), using GCC/Clang builtins (`__builtin_clz`, `__builtin_bitreverse32`)
 * when available, with an optional TI C6000 CGT backend (`__TI_COMPILER_VERSION__`).
 */
#ifndef MPEG_PLATFORM_H
#define MPEG_PLATFORM_H

#include <limits.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
#define MPEG_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define MPEG_ALIGNOF(type) alignof(type)
#else
#define MPEG_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define MPEG_ALIGNOF(type) _Alignof(type)
#endif

/**
 * Overridable TI C6000 CGT linker section names for code and read-only constant tables.
 * Define any of these macros before including headers (or via `-D`) to place sections into
 * custom memory regions (e.g. L2 SRAM), or define `MPEG_NO_CUSTOM_SECTIONS` to disable custom
 * section placement altogether.
 */
#ifndef MPEG_MP3_CODE_SECTION
#define MPEG_MP3_CODE_SECTION ".text:mpeg_mp3"
#endif
#ifndef MPEG_MP3_CONST_SECTION
#define MPEG_MP3_CONST_SECTION ".const:mpeg_mp3"
#endif
#ifndef MPEG_AAC_CODE_SECTION
#define MPEG_AAC_CODE_SECTION ".text:mpeg_aac"
#endif
#ifndef MPEG_AAC_CONST_SECTION
#define MPEG_AAC_CONST_SECTION ".const:mpeg_aac"
#endif
#ifndef MPEG_POW43_CONST_SECTION
#define MPEG_POW43_CONST_SECTION ".const:mpeg_pow43"
#endif

/**
 * Compile-time right-shift headroom for packed signed 24-bit little-endian stereo output
 * (`mpeg_mp3_decode_pcm24` and `mpeg_aac_decode_adts_pcm24`):
 * - `0` (default): standard full-scale signed 24-bit PCM; `[-1.0, +1.0)` maps to `[-2^23, 2^23 - 1]`.
 * - `1`: 6 dB headroom (`2^22` scale, clamped to `[-2.0, 2 - 2^-22]`) for DSP pipelines that retain
 *   inter-sample peak headroom before downstream limiting.
 */
#ifndef MPEG_PCM24_HEADROOM_SHIFT
#define MPEG_PCM24_HEADROOM_SHIFT 0u
#endif

MPEG_STATIC_ASSERT((uint32_t)(MPEG_PCM24_HEADROOM_SHIFT) <= 8u, "mpeg_pcm24_headroom_shift_range");

#define MPEG_PCM24_SCALE ((float)(1u << (23u - (uint32_t)(MPEG_PCM24_HEADROOM_SHIFT))))
#define MPEG_PCM24_LARGEST 0x7fffffu
#define MPEG_PCM24_LEAST (-(float)(1u << (uint32_t)(MPEG_PCM24_HEADROOM_SHIFT)))
#define MPEG_PCM24_MOST ((float)MPEG_PCM24_LARGEST / MPEG_PCM24_SCALE)
#define MPEG_PCM24_MASK 0x00ffffffu

#ifdef __TI_COMPILER_VERSION__

#include <c6x.h>

#ifdef MPEG_NO_CUSTOM_SECTIONS
#define MPEG_CODE_SECTION(name)
#define MPEG_CONST_SECTION(name)
#else
#define MPEG_CODE_SECTION(name) __attribute__((section(name)))
#define MPEG_CONST_SECTION(name) __attribute__((section(name)))
#endif
#define MPEG_ALIGNED(n) __attribute__((aligned(n)))
/** External on TI CGT so interprocedural alias analysis preserves `restrict` across helper calls. */
#define MPEG_DSP_LINKAGE
/** Two-stage pragma so macro arguments expand before `_Pragma` stringizes them. */
#define MPEG_PRAGMA_STR(x) _Pragma(#x)
#define MPEG_PRAGMA(text) MPEG_PRAGMA_STR(text)
#define MPEG_MUST_ITERATE(min, max, mult) MPEG_PRAGMA(MUST_ITERATE(min, max, mult))
#define MPEG_UNROLL(n) MPEG_PRAGMA(UNROLL(n))
#define MPEG_NASSERT(cond) _nassert(cond)
#define MPEG_ALWAYS_INLINE(fn) MPEG_PRAGMA(FUNC_ALWAYS_INLINE(fn))
#define MPEG_NOINLINE(fn) MPEG_PRAGMA(FUNC_CANNOT_INLINE(fn))
#define MPEG_INTERRUPTIBLE(fn) MPEG_PRAGMA(FUNC_INTERRUPT_THRESHOLD(fn, 1))

MPEG_ALWAYS_INLINE(mpeg_store_dw)
static inline void mpeg_store_dw(uint8_t *to, uint32_t low, uint32_t high)
{
    _amem8(to) = _itoll(high, low);
}

typedef __float2_t mpeg_f2_t;

/* Macros preserve the caller's `restrict` qualifier on TI CGT (inlined functions strip it). */
#define mpeg_f2_load(from) _amem8_f2_const(from)
#define mpeg_f2_lo(v) _lof2(v)
#define mpeg_f2_hi(v) _hif2(v)
#define mpeg_f2_store(to, lo, hi) (_amem8_f2(to) = _ftof2((hi), (lo)))

MPEG_ALWAYS_INLINE(mpeg_bitr32)
static inline uint32_t mpeg_bitr32(uint32_t x)
{
    return _bitr(x);
}

/** Counts leading 1-bits of `x` (returns `0..32`, i.e. leftmost `0` bit distance from MSB). */
MPEG_ALWAYS_INLINE(mpeg_lmbd0)
static inline uint32_t mpeg_lmbd0(uint32_t x)
{
    return _lmbd(0u, x);
}

/** Loads 4 unaligned bytes from `p` in big-endian byte order using C674x `LDNW` + `SWAP4` + `PACKLH2`. */
MPEG_ALWAYS_INLINE(mpeg_load_be32)
static inline uint32_t mpeg_load_be32(const uint8_t *p)
{
    uint32_t swapped = _swap4(_mem4_const(p));
    return _packlh2(swapped, swapped);
}

MPEG_ALWAYS_INLINE(mpeg_u32_to_f32)
static inline float mpeg_u32_to_f32(uint32_t bits)
{
    return _itof(bits);
}

MPEG_ALWAYS_INLINE(mpeg_f32_to_u32)
static inline uint32_t mpeg_f32_to_u32(float x)
{
    return _ftoi(x);
}

#else

#define MPEG_CODE_SECTION(name)
#define MPEG_CONST_SECTION(name)
/** Internal DSP helpers stay `static` on host compilers so they never leak external symbols. */
#define MPEG_DSP_LINKAGE static
#if defined(__cplusplus) && __cplusplus >= 201103L
#define MPEG_ALIGNED(n) alignas(n)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define MPEG_ALIGNED(n) _Alignas(n)
#elif defined(__GNUC__) || defined(__clang__)
#define MPEG_ALIGNED(n) __attribute__((aligned(n)))
#elif defined(_MSC_VER)
#define MPEG_ALIGNED(n) __declspec(align(n))
#else
#define MPEG_ALIGNED(n)
#endif
#define MPEG_MUST_ITERATE(min, max, mult)
#define MPEG_UNROLL(n)
#define MPEG_NASSERT(cond) ((void)0)
#define MPEG_ALWAYS_INLINE(fn)
#define MPEG_NOINLINE(fn)
#define MPEG_INTERRUPTIBLE(fn)

static inline void mpeg_store_dw(uint8_t *to, uint32_t low, uint32_t high)
{
    uint32_t byte;

    for (byte = 0u; byte < 4u; byte++) {
        to[byte] = (uint8_t)(low >> (byte * CHAR_BIT));
        to[4u + byte] = (uint8_t)(high >> (byte * CHAR_BIT));
    }
}

typedef struct {
    float lo;
    float hi;
} mpeg_f2_t;

static inline mpeg_f2_t mpeg_f2_load(const float *from)
{
    mpeg_f2_t v;

    v.lo = from[0];
    v.hi = from[1];
    return v;
}

static inline float mpeg_f2_lo(mpeg_f2_t v)
{
    return v.lo;
}

static inline float mpeg_f2_hi(mpeg_f2_t v)
{
    return v.hi;
}

static inline void mpeg_f2_store(float *to, float lo, float hi)
{
    to[0] = lo;
    to[1] = hi;
}

static inline uint32_t mpeg_bitr32(uint32_t x)
{
#if defined(__clang__) && defined(__has_builtin)
#if __has_builtin(__builtin_bitreverse32)
    return __builtin_bitreverse32(x);
#endif
#endif
    x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
    x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
    x = ((x & 0x0f0f0f0fu) << 4u) | ((x >> 4u) & 0x0f0f0f0fu);
    x = ((x & 0x00ff00ffu) << 8u) | ((x >> 8u) & 0x00ff00ffu);
    return (x << 16u) | (x >> 16u);
}

static inline uint32_t mpeg_lmbd0(uint32_t x)
{
    uint32_t inv = ~x;

    if (inv == 0u) {
        return 32u;
    }
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(inv);
#else
    {
        uint32_t n = 0u;

        if ((inv & 0xffff0000u) == 0u) {
            n += 16u;
            inv <<= 16u;
        }
        if ((inv & 0xff000000u) == 0u) {
            n += 8u;
            inv <<= 8u;
        }
        if ((inv & 0xf0000000u) == 0u) {
            n += 4u;
            inv <<= 4u;
        }
        if ((inv & 0xc0000000u) == 0u) {
            n += 2u;
            inv <<= 2u;
        }
        if ((inv & 0x80000000u) == 0u) {
            n += 1u;
        }
        return n;
    }
#endif
}

static inline uint32_t mpeg_load_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24u) | ((uint32_t)p[1] << 16u) | ((uint32_t)p[2] << 8u) | (uint32_t)p[3];
}

static inline float mpeg_u32_to_f32(uint32_t bits)
{
    float x;

    memcpy(&x, &bits, sizeof(x));
    return x;
}

static inline uint32_t mpeg_f32_to_u32(float x)
{
    uint32_t bits;

    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

#endif

/**
 * Reciprocal square root of a positive normal `x` (AAC's noise substitution passes a band's sum of
 * squares), computed from the same bit-level estimate and three Newton steps on every target.
 * Under the same rounding mode (e.g. round-toward-zero, flush-to-zero as on C674x), host and DSP
 * produce bit-identical results (`RSQRSP`'s hardware estimate would differ across targets).
 */
MPEG_ALWAYS_INLINE(mpeg_rsqrtf)
static inline float mpeg_rsqrtf(float x)
{
    float half_x = 0.5f * x;
    uint32_t bits = mpeg_f32_to_u32(x);
    float y = mpeg_u32_to_f32(0x5f375a86u - (bits >> 1u));

    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

#endif
