/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 Thomas Geraghty */

/**
 * Boilerplate shared by fuzz_mp3.c and fuzz_aac.c: input hashing and canary checks for the
 * `LLVMFuzzerTestOneInput` bodies, plus (under `-DFUZZ_STANDALONE`) the seed-mutating driver.
 */
#ifndef MPEG_FUZZ_COMMON_H
#define MPEG_FUZZ_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static uint32_t hash_input(const uint8_t *data, size_t size)
{
    uint32_t h = (uint32_t)size * 2654435761u;
    if (size > 0u) {
        h ^= (uint32_t)data[0] * 40503u;
        h ^= (uint32_t)data[size - 1u] * 12289u;
        h ^= (uint32_t)data[size >> 1u] * 65521u;
    }
    return h;
}

static void check_canary(const uint8_t *buf, size_t len, uint8_t expected)
{
    for (size_t i = 0u; i < len; i++) {
        if (buf[i] != expected) {
            abort();
        }
    }
}

#ifdef FUZZ_STANDALONE
#include <stdio.h>

struct seed_entry {
    const uint8_t *data;
    size_t len;
};

/* Per-codec knobs for the shared mutation driver. */
struct fuzz_config {
    const char *name;
    uint64_t rng_seed;
    /* Upper bounds of the three length buckets used for pure-random inputs. */
    uint32_t random_len_bound[3];
    /* Mutations favour the first `header_bytes` bytes (frame header and side info). */
    size_t header_bytes;
    /* Top bits of the second sync byte (0xE0 for MP3, 0xF0 for ADTS). */
    uint8_t sync_mask;
    /* Writes a plausible frame header into a pure-random buffer, or leaves it untouched. */
    void (*craft_header)(uint8_t *work, size_t len);
};

static uint64_t rng_state;

static uint64_t rng_next(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    rng_state = x;
    return x * 2685821657736338717ull;
}

static uint32_t rng_u32(uint32_t bound)
{
    return (uint32_t)(rng_next() % (uint64_t)bound);
}

static void run_exact_alloc(const uint8_t *buf, size_t len)
{
    if (len == 0u) {
        static const uint8_t dummy = 0u;
        (void)LLVMFuzzerTestOneInput(&dummy, 0u);
        (void)LLVMFuzzerTestOneInput(NULL, 0u);
        return;
    }
    /* Allocate exact byte length so ASan places a redzone immediately at buf + len. */
    uint8_t *copy = (uint8_t *)malloc(len);
    if (copy == NULL) {
        abort();
    }
    memcpy(copy, buf, len);
    (void)LLVMFuzzerTestOneInput(copy, len);
    free(copy);
}

static int fuzz_standalone_main(int argc, char **argv, const struct fuzz_config *cfg, const struct seed_entry *seeds,
                                size_t num_seeds)
{
    unsigned long long iters = 500000ull;
    if (argc > 1) {
        char *end = NULL;
        unsigned long long v = strtoull(argv[1], &end, 10);
        if (end != argv[1] && v > 0ull) {
            iters = v;
        }
    }
    rng_state = cfg->rng_seed;

    /* First run every raw seed verbatim plus empty input. */
    run_exact_alloc(NULL, 0u);
    for (size_t i = 0u; i < num_seeds; i++) {
        run_exact_alloc(seeds[i].data, seeds[i].len);
    }

    uint8_t work[4608];
    for (unsigned long long iter = 0ull; iter < iters; iter++) {
        size_t len;
        uint32_t strat = rng_u32(100u);

        if (strat < 15u) {
            /* Pure random bytes with bias toward short and frame-sized buffers. */
            len = rng_u32(cfg->random_len_bound[rng_u32(3u)]);
            for (size_t i = 0u; i < len; i++) {
                work[i] = (uint8_t)rng_next();
            }
            cfg->craft_header(work, len);
        } else {
            /* Mutate a seed (optionally sliced or spliced with a second seed). */
            const struct seed_entry *s = &seeds[rng_u32((uint32_t)num_seeds)];
            len = s->len;
            if (len > sizeof(work)) {
                len = sizeof(work);
            }
            memcpy(work, s->data, len);

            if (strat < 30u && len > 2u) {
                /* Random truncation or middle slice. */
                size_t start = (rng_u32(2u) == 0u) ? 0u : rng_u32((uint32_t)(len - 1u));
                size_t new_len = 1u + rng_u32((uint32_t)(len - start));
                memmove(work, work + start, new_len);
                len = new_len;
            } else if (strat < 40u) {
                /* Splice two seeds together (or prepend garbage before valid frames). */
                const struct seed_entry *s2 = &seeds[rng_u32((uint32_t)num_seeds)];
                size_t cut1 = (len > 0u) ? rng_u32((uint32_t)len) : 0u;
                size_t add = s2->len;
                if (cut1 + add > sizeof(work)) {
                    add = sizeof(work) - cut1;
                }
                memcpy(work + cut1, s2->data, add);
                len = cut1 + add;
            } else if (strat < 50u && len + 32u <= sizeof(work)) {
                /* Prepend 1..32 random bytes to exercise the resync scanner. */
                size_t pad = 1u + rng_u32(32u);
                memmove(work + pad, work, len);
                for (size_t i = 0u; i < pad; i++) {
                    work[i] = (uint8_t)rng_next();
                }
                len += pad;
            }

            /* Apply 1..12 mutations, heavily targeting header and side-info bytes. */
            if (len > 0u) {
                uint32_t muts = 1u + rng_u32(12u);
                for (uint32_t m = 0u; m < muts; m++) {
                    size_t idx = (rng_u32(2u) == 0u && len > cfg->header_bytes) ? rng_u32((uint32_t)cfg->header_bytes)
                                                                                : rng_u32((uint32_t)len);
                    uint32_t kind = rng_u32(5u);
                    if (kind == 0u) {
                        work[idx] ^= (uint8_t)(1u << rng_u32(8u));
                    } else if (kind == 1u) {
                        work[idx] = (uint8_t)rng_next();
                    } else if (kind == 2u) {
                        static const uint8_t interesting[6] = { 0x00u, 0x01u, 0x7Fu, 0x80u, 0xFEu, 0xFFu };
                        work[idx] = interesting[rng_u32(6u)];
                    } else if (kind == 3u) {
                        work[idx] = (uint8_t)(work[idx] + 1u + rng_u32(15u));
                    } else if (idx + 1u < len) {
                        work[idx] = 0xFFu;
                        work[idx + 1u] = (uint8_t)(cfg->sync_mask | (work[idx + 1u] & (uint8_t)~cfg->sync_mask));
                    }
                }
            }
        }

        run_exact_alloc(work, len);
    }

    printf("%s: %llu iterations passed cleanly\n", cfg->name, iters);
    return 0;
}
#endif /* FUZZ_STANDALONE */

#endif /* MPEG_FUZZ_COMMON_H */
