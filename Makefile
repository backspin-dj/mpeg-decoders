# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Thomas Geraghty

CC ?= cc
AR ?= ar
FUZZ_CC ?= clang
BUILD_DIR ?= build
FUZZ_ITERS ?= 50000

CFLAGS ?= -O2
STRICT_CFLAGS := -std=c11 -Wall -Wextra -Wpedantic -Werror -fno-common -ffp-contract=off
# Zero-runtime signed-overflow and divide-by-zero traps on the library objects (as in CMake and
# build.rs): Clang spells it `-fsanitize-trap=`, GCC `-fsanitize-undefined-trap-on-error`.
# Pass `TRAP_CFLAGS=` (empty) to a toolchain that supports neither.
TRAP_KINDS := signed-integer-overflow,integer-divide-by-zero
IS_CLANG := $(findstring clang,$(shell $(CC) --version 2>/dev/null))
TRAP_CFLAGS := -fsanitize=$(TRAP_KINDS) $(if $(IS_CLANG),-fsanitize-trap=$(TRAP_KINDS),-fsanitize-undefined-trap-on-error)
FUZZ_CFLAGS := -O2 -g -std=c11 -Wall -Wextra -Wpedantic -Werror -fno-common -ffp-contract=off \
               -fsanitize=address,undefined -fno-omit-frame-pointer -DFUZZ_STANDALONE

LIB_SRCS := src/mpeg_pow43.c src/mp3.c src/aac.c
LIB_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(LIB_SRCS))
LIB_ARCHIVE := $(BUILD_DIR)/libmpeg_decoders.a

TEST_BIN := $(BUILD_DIR)/test_c_api
EXAMPLE_BIN := $(BUILD_DIR)/decode_frame
FUZZ_MP3_BIN := $(BUILD_DIR)/fuzz_mp3
FUZZ_AAC_BIN := $(BUILD_DIR)/fuzz_aac

.PHONY: all test example fuzz clean

all: $(LIB_ARCHIVE)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c $(wildcard include/*.h) src/mp3_tables.h src/aac_tables.h src/mpeg_pcm24.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(STRICT_CFLAGS) $(TRAP_CFLAGS) -Iinclude -Isrc -c $< -o $@

$(LIB_ARCHIVE): $(LIB_OBJS)
	$(AR) rcs $@ $(LIB_OBJS)

$(TEST_BIN): tests/c/test_c_api.c tests/fixtures/test_fixtures.h $(LIB_ARCHIVE) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(STRICT_CFLAGS) -Iinclude -Itests/fixtures tests/c/test_c_api.c $(LIB_ARCHIVE) -lm -o $@

test: $(TEST_BIN)
	$(TEST_BIN)

$(EXAMPLE_BIN): examples/decode_frame.c tests/fixtures/test_fixtures.h $(LIB_ARCHIVE) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(STRICT_CFLAGS) -Iinclude -Itests/fixtures examples/decode_frame.c $(LIB_ARCHIVE) -o $@

example: $(EXAMPLE_BIN)
	$(EXAMPLE_BIN)

$(FUZZ_MP3_BIN): tests/fuzz/fuzz_mp3.c tests/fuzz/fuzz_common.h tests/fixtures/test_fixtures.h src/mpeg_pow43.c src/mp3.c | $(BUILD_DIR)
	$(FUZZ_CC) $(FUZZ_CFLAGS) -Iinclude -Isrc -Itests/fixtures tests/fuzz/fuzz_mp3.c src/mpeg_pow43.c src/mp3.c -o $@

$(FUZZ_AAC_BIN): tests/fuzz/fuzz_aac.c tests/fuzz/fuzz_common.h tests/fixtures/test_fixtures.h src/mpeg_pow43.c src/aac.c | $(BUILD_DIR)
	$(FUZZ_CC) $(FUZZ_CFLAGS) -Iinclude -Isrc -Itests/fixtures tests/fuzz/fuzz_aac.c src/mpeg_pow43.c src/aac.c -o $@

fuzz: $(FUZZ_MP3_BIN) $(FUZZ_AAC_BIN)
	$(FUZZ_MP3_BIN) $(FUZZ_ITERS)
	$(FUZZ_AAC_BIN) $(FUZZ_ITERS)

clean:
	rm -rf $(BUILD_DIR)
