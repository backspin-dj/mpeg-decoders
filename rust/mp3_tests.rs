// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Thomas Geraghty

//! Verification suite for the C11/C674x MP3 decoder:
//! - Exact struct sizes and 8-byte alignment
//! - Offline embedded fixture decode verification (CBR, VBR, mono, MPEG-2.5 8 kHz, probe mode)
//! - Bit-for-bit parity between `decode_pcm24` (at all byte alignments) and the reference packer
//! - Multi-stream interleaving invariance sharing one poisoned scratch buffer
//! - Corrupt / truncated / random bitstream fuzzing (zero traps, zero hangs)
//! - C674x RTZ+FTZ arithmetic consistency and `mpeg_pow43` reciprocal rounding invariants
//! - Extended live `ffmpeg` ISO/IEC 11172-4 24-bit conformance tests (`--ignored`)

use std::process::Command;

use crate::ffi::{
    MPEG_POW43_RECIPROCALS, MPEG_POW43_RECIPROCALS_FIRST, MpegMp3FrameInfo, MpegMp3Scratch,
    MpegMp3State,
};
use crate::test_fixtures;
use crate::test_support::{
    ISO_24BIT_MAX_PEAK, ISO_24BIT_MAX_RMS, Xorshift64, assert_f32_bits_eq, ffmpeg_decode_planar,
    reference_pack_planes, stereo_rms,
};
use crate::{MP3_MAX_FRAME_SAMPLES, Mp3Decoder, Mp3Scratch, Mp3Status};

/// Decodes an entire MP3 byte buffer into planar stereo `(left, right)` using our C decoder.
fn decode_all_planar(data: &[u8]) -> (Vec<f32>, Vec<f32>, usize, u32, u32) {
    let mut dec = Mp3Decoder::new();
    let mut scratch = Mp3Scratch::new();
    let mut left_all = Vec::new();
    let mut right_all = Vec::new();
    let mut left = [0.0f32; MP3_MAX_FRAME_SAMPLES];
    let mut right = [0.0f32; MP3_MAX_FRAME_SAMPLES];
    let mut pos = 0usize;
    let mut frames = 0usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u32;

    while pos < data.len() {
        let info = dec.decode_planar(&mut scratch, &data[pos..], &mut left, &mut right);
        if info.status == Mp3Status::NeedData || info.frame_bytes == 0 {
            break;
        }
        pos += info.frame_bytes;
        if info.samples_per_channel > 0 {
            left_all.extend_from_slice(&left[..info.samples_per_channel]);
            right_all.extend_from_slice(&right[..info.samples_per_channel]);
            frames += 1;
            sample_rate = info.sample_rate_hz;
            channels = info.channels;
        }
    }

    (left_all, right_all, frames, sample_rate, channels)
}

/// Decodes an entire MP3 byte buffer into planar stereo `(left, right)` in C674x RTZ+FTZ arithmetic.
#[cfg(has_dsp_arith)]
fn decode_all_planar_in_dsp_arithmetic(data: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let mut dec = Mp3Decoder::new();
    let mut scratch = Mp3Scratch::new();
    let mut left_all = Vec::new();
    let mut right_all = Vec::new();
    let mut left = [0.0f32; MP3_MAX_FRAME_SAMPLES];
    let mut right = [0.0f32; MP3_MAX_FRAME_SAMPLES];
    let mut pos = 0usize;

    while pos < data.len() {
        let info =
            dec.decode_planar_in_dsp_arithmetic(&mut scratch, &data[pos..], &mut left, &mut right);
        if info.status == Mp3Status::NeedData || info.frame_bytes == 0 {
            break;
        }
        pos += info.frame_bytes;
        if info.samples_per_channel > 0 {
            left_all.extend_from_slice(&left[..info.samples_per_channel]);
            right_all.extend_from_slice(&right[..info.samples_per_channel]);
        }
    }

    (left_all, right_all)
}

/// Decodes raw MP3 bytes via `ffmpeg` (`-f mp3` without skipping LAME encoder delay/padding so
/// every frame matches our raw frame-by-frame decoder 1:1) into planar stereo.
fn ffmpeg_decode_raw_mp3(data: &[u8], stereo: bool) -> (Vec<f32>, Vec<f32>) {
    ffmpeg_decode_planar(&["-flags2", "+skip_manual", "-f", "mp3"], data, stereo)
}

/// Generates a synthetic rich test MP3 (tone sweep + harmonics) via `ffmpeg` and returns raw bytes.
fn ffmpeg_encode_mp3(
    sample_rate: u32,
    channels: u32,
    bitrate: &str,
    extra_args: &[&str],
) -> Vec<u8> {
    let ch_layout = if channels == 1 { "mono" } else { "stereo" };
    let expr = if channels == 1 {
        "0.35*sin(2*PI*(220+800*t)*t)+0.25*sin(2*PI*3100*t)*(1+sin(2*PI*7*t))"
    } else {
        "0.35*sin(2*PI*(220+800*t)*t)+0.25*sin(2*PI*3100*t)*(1+sin(2*PI*7*t))|0.35*cos(2*PI*(330+500*t)*t)+0.2*sin(2*PI*5500*t)"
    };
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        &format!("aevalsrc='{expr}':s={sample_rate}:d=2.5:c={ch_layout}"),
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-write_xing",
        "0",
    ]);
    cmd.args(extra_args);
    cmd.args(["-f", "mp3", "pipe:1"]);

    let output = cmd.output().expect("ffmpeg libmp3lame encode");
    assert!(
        output.status.success(),
        "ffmpeg encode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// Finds the best integer sample alignment and asserts ISO/IEC 11172-4 full 24-bit compliance
/// (`RMS < 2^-15/sqrt(12)`, `max < 2^-14`).
fn assert_matches_reference(
    name: &str,
    our_l: &[f32],
    our_r: &[f32],
    ref_l: &[f32],
    ref_r: &[f32],
) {
    assert!(!our_l.is_empty(), "{name}: decoded zero samples");
    assert_eq!(our_l.len(), our_r.len());
    assert_eq!(ref_l.len(), ref_r.len());

    let candidate_offsets: &[(usize, usize)] = &[(0, 0), (1152, 0), (576, 0), (0, 1152), (0, 576)];
    let mut best: Option<(usize, usize, f64, f64, usize)> = None;

    for &(our_off, ref_off) in candidate_offsets {
        if our_off >= our_l.len() || ref_off >= ref_l.len() {
            continue;
        }
        let len = (our_l.len() - our_off).min(ref_l.len() - ref_off);
        if len < 576 {
            continue;
        }
        let mut sq_err = 0.0f64;
        let mut peak_err = 0.0f64;
        for i in 0..len {
            let dl = (f64::from(our_l[our_off + i]) - f64::from(ref_l[ref_off + i])).abs();
            let dr = (f64::from(our_r[our_off + i]) - f64::from(ref_r[ref_off + i])).abs();
            sq_err += dl * dl + dr * dr;
            peak_err = peak_err.max(dl).max(dr);
        }
        let rms = (sq_err / (2.0 * len as f64)).sqrt();
        if best.is_none_or(|b| rms < b.2) {
            best = Some((our_off, ref_off, rms, peak_err, len));
        }
    }

    let (our_off, ref_off, rms, peak_err, len) = best.expect("overlap >= 1 frame");
    let rms_db = if rms > 0.0 {
        20.0 * rms.log10()
    } else {
        f64::NEG_INFINITY
    };
    eprintln!("  [{name}] len={len} rms={rms:.3e} ({rms_db:.1} dBFS) peak={peak_err:.3e}");
    assert!(
        rms < ISO_24BIT_MAX_RMS,
        "{name}: RMS error {rms:.3e} exceeds ISO 24-bit limit {ISO_24BIT_MAX_RMS:.3e} \
         (peak={peak_err:.3e}, our_off={our_off}, ref_off={ref_off}, len={len})"
    );
    assert!(
        peak_err < ISO_24BIT_MAX_PEAK,
        "{name}: peak error {peak_err:.3e} exceeds ISO 24-bit limit {ISO_24BIT_MAX_PEAK:.3e} \
         (rms={rms:.3e}, our_off={our_off}, ref_off={ref_off}, len={len})"
    );
}

#[test]
fn layout_sizes_and_alignment_match_c_contract() {
    assert_eq!(core::mem::size_of::<MpegMp3State>(), 6936);
    assert_eq!(core::mem::align_of::<MpegMp3State>(), 8);
    assert_eq!(core::mem::size_of::<MpegMp3Scratch>(), 9984);
    assert_eq!(core::mem::align_of::<MpegMp3Scratch>(), 8);
    assert_eq!(core::mem::size_of::<MpegMp3FrameInfo>(), 32);
    assert_eq!(core::mem::align_of::<MpegMp3FrameInfo>(), 8);
}

#[test]
fn decodes_embedded_mp3_fixtures_with_valid_metadata_and_energy() {
    let cases = [
        (
            "44k-128k-stereo",
            test_fixtures::mp3_stereo_44k_128(),
            4usize,
            44_100u32,
            2u32,
        ),
        (
            "44k-320k-stereo",
            test_fixtures::mp3_stereo_44k_320(),
            4usize,
            44_100u32,
            2u32,
        ),
        (
            "44k-vbr-stereo",
            test_fixtures::mp3_stereo_44k_vbr(),
            4usize,
            44_100u32,
            2u32,
        ),
        (
            "44k-64k-mono",
            test_fixtures::mp3_mono_44k_64(),
            4usize,
            44_100u32,
            1u32,
        ),
        (
            "mpeg25-8k-mono",
            test_fixtures::mp3_mpeg25_8k_mono(),
            5usize,
            8_000u32,
            1u32,
        ),
    ];

    for (name, data, expect_frames, expect_sr, expect_ch) in cases {
        let mut probe_dec = Mp3Decoder::new();
        let mut scratch = Mp3Scratch::new();
        let probed = probe_dec.probe_frame(&mut scratch, &data);
        assert_eq!(probed.status, Mp3Status::Ok, "{name}: probe status");
        assert_eq!(probed.sample_rate_hz, expect_sr, "{name}: probe sr");
        assert_eq!(probed.channels, expect_ch, "{name}: probe channels");
        assert!(probed.frame_bytes > 0, "{name}: probe frame_bytes");

        let (our_l, our_r, frames, sr, ch) = decode_all_planar(&data);
        assert_eq!(frames, expect_frames, "{name}: frame count");
        assert_eq!(sr, expect_sr, "{name}: sample rate");
        assert_eq!(ch, expect_ch, "{name}: channels");
        assert!(!our_l.is_empty(), "{name}: decoded samples");
        assert_eq!(our_l.len(), our_r.len());
        if expect_ch == 1 {
            assert_eq!(our_l, our_r, "{name}: mono should duplicate to right");
        }
        let rms = stereo_rms(&our_l, &our_r);
        assert!(rms > 0.05 && rms < 1.0, "{name}: unexpected RMS {rms}");
    }
}

#[test]
fn pcm24_matches_reference_pack_planes_bit_for_bit_at_every_alignment() {
    for mp3 in [
        test_fixtures::mp3_stereo_44k_320(),
        test_fixtures::mp3_mono_44k_64(),
    ] {
        let (planar_l, planar_r, frames, _, _) = decode_all_planar(&mp3);
        let expected = reference_pack_planes(&planar_l, &planar_r);

        // Test every byte alignment mod 8 (both even STDW-aligned and odd unaligned offsets).
        for offset in 0usize..8 {
            let mut dec = Mp3Decoder::new();
            let mut scratch = Mp3Scratch::new();
            let mut buf = vec![0xaa_u8; offset + MP3_MAX_FRAME_SAMPLES * 6 + 16];
            let mut actual = Vec::with_capacity(expected.len());
            let mut pos = 0usize;
            let mut decoded_frames = 0usize;

            while pos < mp3.len() {
                let info = dec.decode_pcm24(
                    &mut scratch,
                    &mp3[pos..],
                    &mut buf[offset..offset + MP3_MAX_FRAME_SAMPLES * 6],
                );
                if info.status == Mp3Status::NeedData || info.frame_bytes == 0 {
                    break;
                }
                pos += info.frame_bytes;
                let nbytes = info.samples_per_channel * 6;
                actual.extend_from_slice(&buf[offset..offset + nbytes]);
                assert!(buf[..offset].iter().all(|&b| b == 0xaa));
                assert!(
                    buf[offset + MP3_MAX_FRAME_SAMPLES * 6..]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
                decoded_frames += 1;
            }

            assert_eq!(decoded_frames, frames);
            assert_eq!(
                actual, expected,
                "pcm24 differed from reference_pack_planes at alignment offset {offset}"
            );
        }
    }
}

#[test]
fn two_interleaved_streams_with_poisoned_scratch_match_uninterrupted_decodes_bit_for_bit() {
    let mp3_a = test_fixtures::mp3_stereo_44k_128();
    let mp3_b = test_fixtures::mp3_stereo_44k_320();

    let (ref_al, ref_ar, _, _, _) = decode_all_planar(&mp3_a);
    let (ref_bl, ref_br, _, _, _) = decode_all_planar(&mp3_b);

    let mut dec_a = Mp3Decoder::new();
    let mut dec_b = Mp3Decoder::new();
    let mut scratch = Mp3Scratch::new();
    let mut pos_a = 0usize;
    let mut pos_b = 0usize;
    let mut out_al = Vec::new();
    let mut out_ar = Vec::new();
    let mut out_bl = Vec::new();
    let mut out_br = Vec::new();
    let mut l = [0.0f32; MP3_MAX_FRAME_SAMPLES];
    let mut r = [0.0f32; MP3_MAX_FRAME_SAMPLES];

    loop {
        let mut progressed = false;
        if pos_a < mp3_a.len() {
            scratch.poison(0xa5);
            let info = dec_a.decode_planar(&mut scratch, &mp3_a[pos_a..], &mut l, &mut r);
            if info.status != Mp3Status::NeedData && info.frame_bytes > 0 {
                pos_a += info.frame_bytes;
                out_al.extend_from_slice(&l[..info.samples_per_channel]);
                out_ar.extend_from_slice(&r[..info.samples_per_channel]);
                progressed = true;
            }
        }
        if pos_b < mp3_b.len() {
            scratch.poison(0x5a);
            let info = dec_b.decode_planar(&mut scratch, &mp3_b[pos_b..], &mut l, &mut r);
            if info.status != Mp3Status::NeedData && info.frame_bytes > 0 {
                pos_b += info.frame_bytes;
                out_bl.extend_from_slice(&l[..info.samples_per_channel]);
                out_br.extend_from_slice(&r[..info.samples_per_channel]);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    assert_f32_bits_eq(&out_al, &ref_al);
    assert_f32_bits_eq(&out_ar, &ref_ar);
    assert_f32_bits_eq(&out_bl, &ref_bl);
    assert_f32_bits_eq(&out_br, &ref_br);
}

#[test]
fn damaged_truncated_and_fuzzed_bitstreams_never_trap_or_hang() {
    let valid = test_fixtures::mp3_stereo_44k_320();
    let mut dec = Mp3Decoder::new();
    let mut scratch = Mp3Scratch::new();
    let mut l = [0.0f32; MP3_MAX_FRAME_SAMPLES];
    let mut r = [0.0f32; MP3_MAX_FRAME_SAMPLES];

    // 1. Empty, tiny, all-zero, all-0xff buffers.
    for buf in [
        &[][..],
        &[0xff][..],
        &[0xff, 0xfb][..],
        &[0u8; 4096][..],
        &[0xffu8; 4096][..],
    ] {
        let info = dec.decode_planar(&mut scratch, buf, &mut l, &mut r);
        assert_eq!(info.status, Mp3Status::NeedData);
        assert_eq!(info.samples_per_channel, 0);
    }

    // 2. Starting mid-stream exercises resync and lost-frame concealment.
    dec.reset();
    let mid = &valid[valid.len() / 3..];
    let mut saw_frame = false;
    let mut pos = 0usize;
    while pos < mid.len() {
        let info = dec.decode_planar(&mut scratch, &mid[pos..], &mut l, &mut r);
        if info.status == Mp3Status::NeedData || info.frame_bytes == 0 {
            break;
        }
        pos += info.frame_bytes;
        if info.status == Mp3Status::LostFrame {
            assert!(l[..info.samples_per_channel].iter().all(|&x| x == 0.0));
            assert!(r[..info.samples_per_channel].iter().all(|&x| x == 0.0));
        } else if info.status == Mp3Status::Ok {
            saw_frame = true;
        }
    }
    assert!(
        saw_frame,
        "mid-stream start should recover and decode OK frames"
    );

    // 3. Deterministic bit-flip fuzzing over valid frames.
    let mut rng = Xorshift64::new(0x9e37_79b9_7f4a_7c15);

    for _case in 0..80 {
        let mutated = rng.corrupt(&valid);
        dec.reset();
        let mut p = 0usize;
        let mut steps = 0usize;
        while p < mutated.len() && steps < 256 {
            let info = dec.decode_planar(&mut scratch, &mutated[p..], &mut l, &mut r);
            if info.status == Mp3Status::NeedData || info.frame_bytes == 0 {
                break;
            }
            assert!(
                l[..info.samples_per_channel]
                    .iter()
                    .chain(&r[..info.samples_per_channel])
                    .all(|sample| sample.is_finite()),
                "non-finite output sample at offset {p}"
            );
            p += info.frame_bytes;
            steps += 1;
        }
        assert!(steps < 256, "decoder still stepping after 256 frames");
    }
}

#[cfg(has_dsp_arith)]
#[test]
fn decodes_embedded_mp3_in_c674x_rtz_ftz_arithmetic() {
    let mp3 = test_fixtures::mp3_stereo_44k_320();
    let (host_l, host_r, _, _, _) = decode_all_planar(&mp3);
    let (left_all, right_all) = decode_all_planar_in_dsp_arithmetic(&mp3);

    assert_matches_reference(
        "embedded-dsp-rtz-ftz-320k",
        &left_all,
        &right_all,
        &host_l,
        &host_r,
    );
}

/// The C674x's `RCPSP` is an 8-bit estimate, so `mpeg_pow43`'s fallback divides by a table load:
/// every entry must equal `1.0f / (64 * k)` rounded toward zero so host and C674x match bit-for-bit.
#[test]
fn pow43_fallback_reciprocals_match_rtz_f64() {
    // SAFETY: a `const` C array of `MPEG_POW43_RECIPROCALS_LEN` floats, never written.
    let reciprocals = unsafe { MPEG_POW43_RECIPROCALS };

    // Each product is exact in `f64`: a 24-bit significand times a divisor of at most 13 bits.
    let not_truncated: Vec<u32> = (MPEG_POW43_RECIPROCALS_FIRST..)
        .zip(reciprocals)
        .filter(|&(k, reciprocal)| {
            let divisor = f64::from(64 * k);
            f64::from(reciprocal) * divisor > 1.0
                || f64::from(reciprocal.next_up()) * divisor <= 1.0
        })
        .map(|(k, _)| k)
        .collect();

    assert_eq!(
        not_truncated,
        Vec::<u32>::new(),
        "these k's reciprocals aren't 1/(64k) rounded toward zero"
    );
    assert_eq!(
        MPEG_POW43_RECIPROCALS_FIRST + reciprocals.len() as u32 - 1,
        128
    );
}

#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_embedded_mp3_fixtures_meet_24bit_iso_compliance() {
    let cases = [
        (
            "fixture-44k-128k-stereo",
            test_fixtures::mp3_stereo_44k_128(),
            true,
        ),
        (
            "fixture-44k-320k-stereo",
            test_fixtures::mp3_stereo_44k_320(),
            true,
        ),
        (
            "fixture-44k-vbr-stereo",
            test_fixtures::mp3_stereo_44k_vbr(),
            true,
        ),
        (
            "fixture-44k-64k-mono",
            test_fixtures::mp3_mono_44k_64(),
            false,
        ),
        (
            "fixture-mpeg25-8k-mono",
            test_fixtures::mp3_mpeg25_8k_mono(),
            false,
        ),
    ];

    for (name, mp3, stereo) in cases {
        let (our_l, our_r, _, _, _) = decode_all_planar(&mp3);
        let (ref_l, ref_r) = ffmpeg_decode_raw_mp3(&mp3, stereo);
        assert_matches_reference(name, &our_l, &our_r, &ref_l, &ref_r);
    }
}

#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_decodes_mpeg1_mpeg2_mpeg25_mono_ms_and_vbr_to_24bit_iso_compliance() {
    let cases: &[(&str, u32, u32, &str, &[&str])] = &[
        ("mpeg1-44k-320k-stereo", 44_100, 2, "320k", &[]),
        (
            "mpeg1-44k-128k-jstereo",
            44_100,
            2,
            "128k",
            &["-joint_stereo", "1"],
        ),
        (
            "mpeg1-44k-64k-jstereo",
            44_100,
            2,
            "64k",
            &["-joint_stereo", "1"],
        ),
        ("mpeg1-48k-192k-stereo", 48_000, 2, "192k", &[]),
        ("mpeg1-32k-128k-stereo", 32_000, 2, "128k", &[]),
        ("mpeg1-44k-96k-mono", 44_100, 1, "96k", &[]),
        ("mpeg1-44k-vbr", 44_100, 2, "192k", &["-q:a", "2"]),
        ("mpeg2-24k-64k-stereo", 24_000, 2, "64k", &[]),
        (
            "mpeg2-22k-32k-jstereo",
            22_050,
            2,
            "32k",
            &["-joint_stereo", "1"],
        ),
        ("mpeg2-16k-48k-mono", 16_000, 1, "48k", &[]),
        ("mpeg25-11k-32k-mono", 11_025, 1, "32k", &[]),
        ("mpeg25-8k-24k-mono", 8_000, 1, "24k", &[]),
    ];

    for &(name, sr, ch, br, extra) in cases {
        let mp3 = ffmpeg_encode_mp3(sr, ch, br, extra);
        let (our_l, our_r, frames, got_sr, got_ch) = decode_all_planar(&mp3);
        assert!(frames >= 20, "{name}: decoded only {frames} frames");
        assert_eq!(got_sr, sr, "{name}: sample rate");
        assert_eq!(got_ch, ch, "{name}: channel count");

        let (ref_l, ref_r) = ffmpeg_decode_raw_mp3(&mp3, ch == 2);
        assert_matches_reference(name, &our_l, &our_r, &ref_l, &ref_r);
    }
}

#[cfg(has_dsp_arith)]
#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_decodes_to_24bit_iso_compliance_in_c674x_rtz_ftz_arithmetic() {
    let mp3 = ffmpeg_encode_mp3(44_100, 2, "320k", &[]);
    let (ref_l, ref_r) = ffmpeg_decode_raw_mp3(&mp3, true);
    let (left_all, right_all) = decode_all_planar_in_dsp_arithmetic(&mp3);

    assert_matches_reference("dsp-rtz-ftz-320k", &left_all, &right_all, &ref_l, &ref_r);
}
