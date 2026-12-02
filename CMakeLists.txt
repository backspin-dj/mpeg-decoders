# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Thomas Geraghty

cmake_minimum_required(VERSION 3.16)
project(mpeg_decoders VERSION 0.1.0 LANGUAGES C)

include(CTest)
include(CheckCCompilerFlag)
include(GNUInstallDirs)

option(MPEG_DECODERS_BUILD_EXAMPLES "Build standalone C11 examples" ON)
set(MPEG_DECODERS_PCM24_HEADROOM_SHIFT "0" CACHE STRING
    "Right-shift headroom bits for pcm24 output (0 = standard full-scale [-1.0, +1.0), 1 = 6 dB headroom [-2.0, +2.0))")

add_library(mpeg_decoders STATIC
    src/mpeg_pow43.c
    src/mp3.c
    src/aac.c
)
add_library(mpeg_decoders::mpeg_decoders ALIAS mpeg_decoders)

target_include_directories(mpeg_decoders
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/mpeg_decoders>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_features(mpeg_decoders PUBLIC c_std_11)
set_target_properties(mpeg_decoders PROPERTIES
    C_EXTENSIONS OFF
    PUBLIC_HEADER "include/mpeg_platform.h;include/mpeg_pow43.h;include/mp3.h;include/aac.h"
)

target_compile_definitions(mpeg_decoders PUBLIC
    MPEG_PCM24_HEADROOM_SHIFT=${MPEG_DECODERS_PCM24_HEADROOM_SHIFT}u
)

# Strict warnings shared by the library, the C API test and the example.
if(MSVC)
    set(MPEG_WARNING_FLAGS /W4 /WX)
else()
    set(MPEG_WARNING_FLAGS -Wall -Wextra -Wpedantic -Werror -fno-common -ffp-contract=off)
endif()
target_compile_options(mpeg_decoders PRIVATE ${MPEG_WARNING_FLAGS})

if(NOT MSVC)

    # Enable zero-runtime signed-overflow and divide-by-zero traps when supported.
    set(_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(_saved_req_link "${CMAKE_REQUIRED_LINK_OPTIONS}")
    set(CMAKE_REQUIRED_FLAGS "-fsanitize-trap=signed-integer-overflow,integer-divide-by-zero")
    set(CMAKE_REQUIRED_LINK_OPTIONS
        -fsanitize=signed-integer-overflow,integer-divide-by-zero
        -fsanitize-trap=signed-integer-overflow,integer-divide-by-zero
    )
    check_c_compiler_flag("-fsanitize=signed-integer-overflow,integer-divide-by-zero" MPEG_HAS_UBSAN_TRAP)
    if(MPEG_HAS_UBSAN_TRAP)
        target_compile_options(mpeg_decoders PRIVATE
            -fsanitize=signed-integer-overflow,integer-divide-by-zero
            -fsanitize-trap=signed-integer-overflow,integer-divide-by-zero
        )
    else()
        set(CMAKE_REQUIRED_FLAGS "-fsanitize-undefined-trap-on-error")
        set(CMAKE_REQUIRED_LINK_OPTIONS
            -fsanitize=signed-integer-overflow,integer-divide-by-zero
            -fsanitize-undefined-trap-on-error
        )
        check_c_compiler_flag("-fsanitize=signed-integer-overflow,integer-divide-by-zero" MPEG_HAS_UBSAN_TRAP_GCC)
        if(MPEG_HAS_UBSAN_TRAP_GCC)
            target_compile_options(mpeg_decoders PRIVATE
                -fsanitize=signed-integer-overflow,integer-divide-by-zero
                -fsanitize-undefined-trap-on-error
            )
        endif()
    endif()
    set(CMAKE_REQUIRED_FLAGS "${_saved_req_flags}")
    set(CMAKE_REQUIRED_LINK_OPTIONS "${_saved_req_link}")
endif()

if(BUILD_TESTING)
    add_executable(test_c_api tests/c/test_c_api.c)
    target_link_libraries(test_c_api PRIVATE mpeg_decoders)
    target_include_directories(test_c_api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
    target_compile_features(test_c_api PRIVATE c_std_11)
    set_target_properties(test_c_api PROPERTIES C_EXTENSIONS OFF)
    target_compile_options(test_c_api PRIVATE ${MPEG_WARNING_FLAGS})
    if(NOT MSVC)
        find_library(MPEG_MATH_LIB m)
        if(MPEG_MATH_LIB)
            target_link_libraries(test_c_api PRIVATE "${MPEG_MATH_LIB}")
        endif()
    endif()
    add_test(NAME test_c_api COMMAND test_c_api)
endif()

if(MPEG_DECODERS_BUILD_EXAMPLES)
    add_executable(decode_frame examples/decode_frame.c)
    target_link_libraries(decode_frame PRIVATE mpeg_decoders)
    target_include_directories(decode_frame PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
    target_compile_features(decode_frame PRIVATE c_std_11)
    set_target_properties(decode_frame PROPERTIES C_EXTENSIONS OFF)
    target_compile_options(decode_frame PRIVATE ${MPEG_WARNING_FLAGS})
endif()

install(TARGETS mpeg_decoders
    EXPORT mpeg_decodersTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mpeg_decoders
)

install(EXPORT mpeg_decodersTargets
    NAMESPACE mpeg_decoders::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mpeg_decoders
)

# `find_package(mpeg_decoders)` loads this config, which pulls in the exported targets.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/mpeg_decodersConfig.cmake"
    "include(\"\${CMAKE_CURRENT_LIST_DIR}/mpeg_decodersTargets.cmake\")\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/mpeg_decodersConfig.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/mpeg_decoders
)
