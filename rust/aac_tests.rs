// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Thomas Geraghty

//! Verification suite for the C11/C674x AAC-LC decoder:
//! - Exact struct sizes and 8-byte alignment
//! - Offline embedded fixture decode verification (stereo 44.1/48 kHz, mono 44.1 kHz)
//! - Raw AU, CRC ADTS, and garbage-prefixed ADTS bit-for-bit parity
//! - Bit-for-bit parity between `decode_adts_pcm24` (at all byte alignments) and reference packer
//! - Multi-stream interleaving invariance sharing one poisoned scratch buffer
//! - C674x RTZ+FTZ arithmetic consistency
//! - Malformed, truncated, multiblock, non-LC, and overlong-escape+pulse rejection
//! - Extended live `ffmpeg` ISO/IEC 14496-4 24-bit conformance tests (`--ignored`)

use std::process::Command;

use crate::ffi;
use crate::test_fixtures;
use crate::test_support::{
    ISO_24BIT_MAX_PEAK, ISO_24BIT_MAX_RMS, Xorshift64, assert_f32_bits_eq, ffmpeg_decode_planar,
    reference_pack_planes, stereo_rms,
};
use crate::{AAC_FRAME_SAMPLES, AacDecoder, AacScratch, AacStatus};

/// Encodes a rich synthetic stereo/mono signal (chirp + harmonics + sharp transients + bursts to
/// trigger ONLY_LONG, LONG_START, EIGHT_SHORT, LONG_STOP, TNS, M/S, and IS) into ADTS AAC-LC.
fn ffmpeg_encode_adts(
    encoder: &str,
    sample_rate: u32,
    channels: u32,
    bitrate: &str,
    extra_args: &[&str],
) -> Vec<u8> {
    let expr = if channels == 1 {
        "0.28*sin(2*PI*(180+350*t)*t)+0.22*sin(2*PI*2400*t)*exp(-25*mod(t,0.125))+0.18*sin(2*PI*5500*t)*lt(mod(t,0.25),0.015)"
    } else {
        "0.28*sin(2*PI*(180+350*t)*t)+0.22*sin(2*PI*2400*t)*exp(-25*mod(t,0.125))+0.18*sin(2*PI*5500*t)*lt(mod(t,0.25),0.015)|0.25*cos(2*PI*(260+280*t)*t)+0.20*sin(2*PI*3100*t)*exp(-20*mod(t+0.05,0.125))-0.15*sin(2*PI*4200*t)*lt(mod(t,0.20),0.012)"
    };
    let filter = format!("aevalsrc='{expr}':s={sample_rate}:d=2.2");

    let mut args: Vec<&str> = vec![
        "-v", "error", "-f", "lavfi", "-i", &filter, "-c:a", encoder, "-b:a", bitrate,
    ];
    if encoder == "aac" {
        args.extend_from_slice(&["-profile:a", "aac_low"]);
    }
    args.extend_from_slice(extra_args);
    args.extend_from_slice(&["-f", "adts", "pipe:1"]);

    let output = Command::new("ffmpeg")
        .args(&args)
        .output()
        .expect("ffmpeg must be installed for differential AAC tests");
    assert!(
        output.status.success(),
        "ffmpeg encode ({encoder} {sample_rate}Hz {bitrate}) failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.stdout.is_empty());
    output.stdout
}

/// Decodes an ADTS stream via `ffmpeg` into planar stereo `(left, right)` f32le.
fn ffmpeg_decode_adts(data: &[u8], stereo: bool) -> (Vec<f32>, Vec<f32>) {
    ffmpeg_decode_planar(&["-f", "aac"], data, stereo)
}

fn decode_all_adts_planar(data: &[u8]) -> (Vec<f32>, Vec<f32>, usize, u32, u32) {
    let mut dec = AacDecoder::new();
    let mut scratch = AacScratch::new();
    let mut left_all = Vec::new();
    let mut right_all = Vec::new();
    let mut left = [0.0f32; AAC_FRAME_SAMPLES];
    let mut right = [0.0f32; AAC_FRAME_SAMPLES];
    let mut pos = 0usize;
    let mut frames = 0usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u32;

    while pos < data.len() {
        let info = dec.decode_adts_planar(&mut scratch, &data[pos..], &mut left, &mut right);
        if info.status == AacStatus::NeedData || info.frame_bytes == 0 {
            break;
        }
        assert_eq!(
            info.status,
            AacStatus::Ok,
            "unexpected AAC decode failure at offset {pos}: {info:?}"
        );
        pos += info.frame_bytes;
        left_all.extend_from_slice(&left[..info.samples_per_channel]);
        right_all.extend_from_slice(&right[..info.samples_per_channel]);
        frames += 1;
        sample_rate = info.sample_rate_hz;
        channels = info.channels;
    }

    (left_all, right_all, frames, sample_rate, channels)
}

#[cfg(has_dsp_arith)]
fn decode_all_adts_planar_in_dsp_arithmetic(data: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let mut dec = AacDecoder::new();
    let mut scratch = AacScratch::new();
    let mut left_all = Vec::new();
    let mut right_all = Vec::new();
    let mut left = [0.0f32; AAC_FRAME_SAMPLES];
    let mut right = [0.0f32; AAC_FRAME_SAMPLES];
    let mut pos = 0usize;

    while pos < data.len() {
        let info = dec.decode_adts_planar_in_dsp_arithmetic(
            &mut scratch,
            &data[pos..],
            &mut left,
            &mut right,
        );
        if info.status == AacStatus::NeedData || info.frame_bytes == 0 {
            break;
        }
        assert_eq!(info.status, AacStatus::Ok);
        pos += info.frame_bytes;
        left_all.extend_from_slice(&left[..info.samples_per_channel]);
        right_all.extend_from_slice(&right[..info.samples_per_channel]);
    }

    (left_all, right_all)
}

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
    assert_eq!(
        our_l.len(),
        ref_l.len(),
        "{name}: sample count mismatch: ours={} ref={}",
        our_l.len(),
        ref_l.len()
    );

    let mut sq_err = 0.0f64;
    let mut peak = 0.0f64;
    for i in 0..our_l.len() {
        let dl = f64::from(our_l[i]) - f64::from(ref_l[i]);
        let dr = f64::from(our_r[i]) - f64::from(ref_r[i]);
        assert!(
            our_l[i].is_finite() && our_r[i].is_finite(),
            "{name}: non-finite sample at {i}"
        );
        sq_err += dl * dl + dr * dr;
        peak = peak.max(dl.abs()).max(dr.abs());
    }
    let rms = (sq_err / (2.0 * our_l.len() as f64)).sqrt();
    let dbfs = if rms > 0.0 {
        20.0 * rms.log10()
    } else {
        -300.0
    };
    eprintln!(
        "  [{name}] len={} rms={rms:.3e} ({dbfs:.1} dBFS) peak={peak:.3e}",
        our_l.len()
    );

    assert!(
        rms < ISO_24BIT_MAX_RMS,
        "{name}: RMS error {rms:.3e} exceeds ISO 24-bit limit {ISO_24BIT_MAX_RMS:.3e}"
    );
    assert!(
        peak < ISO_24BIT_MAX_PEAK,
        "{name}: peak error {peak:.3e} exceeds ISO 24-bit limit {ISO_24BIT_MAX_PEAK:.3e}"
    );
}

/// MSB-first bit writer for hand-built AAC payloads.
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    used: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            used: 0,
        }
    }

    fn put(&mut self, val: u32, bits: u8) {
        for i in (0..bits).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
        }
    }

    fn align(&mut self) {
        if self.used != 0 {
            self.put(0, 8 - self.used);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

/// Wraps a raw mono AAC-LC payload in a 7-byte ADTS header (44.1 kHz, no CRC).
fn make_adts(payload: &[u8]) -> Vec<u8> {
    let len = 7 + payload.len();
    let mut out = vec![
        0xff,
        0xf1,                // MPEG-4, layer 0, no CRC
        (1 << 6) | (4 << 2), // profile=1 (AAC-LC), sr_idx=4 (44.1 kHz), ch_cfg=1
        (1 << 6) | ((len >> 11) as u8 & 0x03),
        (len >> 3) as u8,
        ((len as u8 & 0x07) << 5) | 0x1f,
        0xfc,
    ];
    out.extend_from_slice(payload);
    out
}

/// Builds a 2-frame mono ADTS stream containing `ID_FIL`, aligned `ID_DSE`, `ID_SCE` with two
/// pulse-tool impulses, and a trailing silent frame to flush overlap-add.
fn build_pulse_fil_dse_stream() -> Vec<u8> {
    let mut bw = BitWriter::new();
    // ID_FIL: 3 bits id=6, 4 bits count=2, 16 bits fill payload
    bw.put(6, 3);
    bw.put(2, 4);
    bw.put(0xabcd, 16);
    // ID_DSE: 3 bits id=4, 4 bits tag=0, 1 bit align=1, 8 bits count=2, align, 16 bits data
    bw.put(4, 3);
    bw.put(0, 4);
    bw.put(1, 1);
    bw.put(2, 8);
    bw.align();
    bw.put(0x1234, 16);
    // ID_SCE: 3 bits id=0, 4 bits tag=0, global_gain=160
    bw.put(0, 3);
    bw.put(0, 4);
    bw.put(160, 8);
    // ics_info: reserved=0, ONLY_LONG=0, KBD=1, max_sfb=4, pred=0
    bw.put(0, 1);
    bw.put(0, 2);
    bw.put(1, 1);
    bw.put(4, 6);
    bw.put(0, 1);
    // section_data: 1 section, HCB 1 (4-tuple signed), len=4 -> 16 spectral bins (4 tuples)
    bw.put(1, 4);
    bw.put(4, 5);
    // scalefactors: 4 bands, dpcm=0 ('0' each)
    bw.put(0, 4);
    // pulse_data_present=1: 2 pulses starting at sfb 1 (bin 4), offsets +1 (amp=7) and +3 (amp=5)
    bw.put(1, 1);
    bw.put(1, 2);
    bw.put(1, 6);
    bw.put(1, 5);
    bw.put(7, 4);
    bw.put(3, 5);
    bw.put(5, 4);
    bw.put(0, 1); // tns_data_present = 0
    bw.put(0, 1); // gain_control_data_present = 0
    // spectral_data: 4 zero tuples ('0' each in HCB 1)
    bw.put(0, 4);
    bw.put(7, 3); // ID_END
    let frame0 = bw.finish();

    let mut bw1 = BitWriter::new();
    bw1.put(0, 3);
    bw1.put(0, 4);
    bw1.put(100, 8);
    bw1.put(0, 1);
    bw1.put(0, 2);
    bw1.put(1, 1);
    bw1.put(0, 6);
    bw1.put(0, 1);
    bw1.put(0, 1); // pulse=0
    bw1.put(0, 1); // tns=0
    bw1.put(0, 1); // gain=0
    bw1.put(7, 3); // ID_END
    let frame1 = bw1.finish();

    let mut stream = make_adts(&frame0);
    stream.extend_from_slice(&make_adts(&frame1));
    stream
}

/// The byte length of the ADTS frame at the start of `frame`.
fn adts_frame_len(frame: &[u8]) -> usize {
    (usize::from(frame[3] & 0x03) << 11) | (usize::from(frame[4]) << 3) | usize::from(frame[5] >> 5)
}

#[test]
fn aac_layout_sizes_and_alignment_match_c_contract() {
    assert_eq!(core::mem::size_of::<ffi::MpegAacState>(), 8_200);
    assert_eq!(core::mem::align_of::<ffi::MpegAacState>(), 8);
    assert_eq!(core::mem::size_of::<ffi::MpegAacScratch>(), 24_800);
    assert_eq!(core::mem::align_of::<ffi::MpegAacScratch>(), 8);
    assert_eq!(core::mem::size_of::<ffi::MpegAacFrameInfo>(), 24);
}

#[test]
fn decodes_embedded_aac_fixtures_with_valid_metadata_and_energy() {
    let cases = [
        (
            "44k-128k-stereo",
            test_fixtures::aac_stereo_44k_128(),
            5usize,
            44_100u32,
            2u32,
        ),
        (
            "48k-256k-stereo",
            test_fixtures::aac_stereo_48k_256(),
            4usize,
            48_000u32,
            2u32,
        ),
        (
            "44k-64k-mono",
            test_fixtures::aac_mono_44k_64(),
            5usize,
            44_100u32,
            1u32,
        ),
    ];

    for (name, adts, expect_frames, expect_sr, expect_ch) in cases {
        let (our_l, our_r, frames, sr, ch) = decode_all_adts_planar(&adts);
        assert_eq!(frames, expect_frames, "{name}: frame count");
        assert_eq!(sr, expect_sr, "{name}: sample rate");
        assert_eq!(ch, expect_ch, "{name}: channels");
        assert_eq!(our_l.len(), expect_frames * AAC_FRAME_SAMPLES);
        assert_eq!(our_l.len(), our_r.len());
        if expect_ch == 1 {
            assert_eq!(our_l, our_r, "{name}: mono should duplicate to right");
        }
        let rms = stereo_rms(&our_l, &our_r);
        assert!(rms > 0.05 && rms < 1.0, "{name}: unexpected RMS {rms}");
    }
}

#[test]
fn raw_decode_and_garbage_prefixed_adts_match_clean_adts_bit_for_bit() {
    let adts = test_fixtures::aac_stereo_48k_256();
    let (clean_l, clean_r, frames, _, _) = decode_all_adts_planar(&adts);
    assert_eq!(frames, 4);

    // 1. Decode via `decode_raw_planar` by stripping each 7-byte ADTS header.
    let mut raw_dec = AacDecoder::new();
    let mut scratch = AacScratch::new();
    let mut raw_l = Vec::new();
    let mut raw_r = Vec::new();
    let mut l = [0.0f32; AAC_FRAME_SAMPLES];
    let mut r = [0.0f32; AAC_FRAME_SAMPLES];
    let mut pos = 0usize;
    while pos + 7 <= adts.len() {
        let frame_len = adts_frame_len(&adts[pos..]);
        let hdr_len = if (adts[pos + 1] & 1) != 0 { 7 } else { 9 };
        let sr_idx = u32::from((adts[pos + 2] >> 2) & 0x0f);
        let payload = &adts[pos + hdr_len..pos + frame_len];
        let info = raw_dec.decode_raw_planar(&mut scratch, payload, sr_idx, &mut l, &mut r);
        assert_eq!(info.status, AacStatus::Ok);
        raw_l.extend_from_slice(&l);
        raw_r.extend_from_slice(&r);
        pos += frame_len;
    }
    assert_f32_bits_eq(&raw_l, &clean_l);
    assert_f32_bits_eq(&raw_r, &clean_r);

    // 2. Leading garbage before ADTS stream must be skipped cleanly.
    let mut prefixed = vec![0x00, 0x12, 0x34, 0xff, 0x00, 0x55, 0xaa, 0x77];
    prefixed.extend_from_slice(&adts);
    let (pref_l, pref_r, _, _, _) = decode_all_adts_planar(&prefixed);
    assert_f32_bits_eq(&pref_l, &clean_l);
    assert_f32_bits_eq(&pref_r, &clean_r);

    // 3. 9-byte ADTS header with CRC (`protection_absent = 0`) must match bit-for-bit.
    let mut crc_adts = Vec::with_capacity(adts.len() + frames * 2);
    let mut pos = 0usize;
    while pos + 7 <= adts.len() {
        let frame_len = adts_frame_len(&adts[pos..]);
        let new_len = frame_len + 2;
        let mut hdr = [0u8; 9];
        hdr[..7].copy_from_slice(&adts[pos..pos + 7]);
        hdr[1] &= !1u8; // protection_absent = 0 (CRC present)
        hdr[3] = (hdr[3] & 0xfc) | ((new_len >> 11) as u8 & 0x03);
        hdr[4] = (new_len >> 3) as u8;
        hdr[5] = ((new_len as u8 & 0x07) << 5) | (hdr[5] & 0x1f);
        hdr[7] = 0xde;
        hdr[8] = 0xad;
        crc_adts.extend_from_slice(&hdr);
        crc_adts.extend_from_slice(&adts[pos + 7..pos + frame_len]);
        pos += frame_len;
    }
    let (crc_l, crc_r, _, _, _) = decode_all_adts_planar(&crc_adts);
    assert_f32_bits_eq(&crc_l, &clean_l);
    assert_f32_bits_eq(&crc_r, &clean_r);
}

#[test]
fn pulse_data_and_fil_dse_elements_decode_cleanly_offline() {
    let stream = build_pulse_fil_dse_stream();
    let (our_l, our_r, frames, sr, ch) = decode_all_adts_planar(&stream);
    assert_eq!(frames, 2);
    assert_eq!(sr, 44_100);
    assert_eq!(ch, 1);
    assert_eq!(our_l, our_r);
    let peak_sig = our_l.iter().fold(0.0f32, |m, &x| {
        assert!(x.is_finite());
        m.max(x.abs())
    });
    assert!(
        peak_sig > 0.01,
        "expected audible pulse signal, got peak={peak_sig}"
    );
}

#[test]
fn pcm24_matches_reference_pack_planes_bit_for_bit_at_every_alignment() {
    for adts in [
        test_fixtures::aac_stereo_48k_256(),
        test_fixtures::aac_mono_44k_64(),
    ] {
        let (planar_l, planar_r, frames, _, _) = decode_all_adts_planar(&adts);
        assert!(frames >= 4);
        let expected = reference_pack_planes(&planar_l, &planar_r);

        for offset in 0usize..8 {
            let mut dec = AacDecoder::new();
            let mut scratch = AacScratch::new();
            let mut actual = Vec::with_capacity(expected.len());
            let mut buf = vec![0xaa_u8; offset + AAC_FRAME_SAMPLES * 6 + 16];
            let mut pos = 0usize;

            while pos < adts.len() {
                let info = dec.decode_adts_pcm24(&mut scratch, &adts[pos..], &mut buf[offset..]);
                if info.status == AacStatus::NeedData || info.frame_bytes == 0 {
                    break;
                }
                assert_eq!(info.status, AacStatus::Ok);
                pos += info.frame_bytes;
                let nbytes = info.samples_per_channel * 6;
                actual.extend_from_slice(&buf[offset..offset + nbytes]);
                assert!(buf[..offset].iter().all(|&b| b == 0xaa));
                assert!(
                    buf[offset + AAC_FRAME_SAMPLES * 6..]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
            }

            assert_eq!(actual, expected, "pcm24 mismatch at offset {offset}");
        }
    }
}

#[test]
fn three_streams_sharing_poisoned_scratch_match_uninterrupted_bit_for_bit() {
    let stream_a = test_fixtures::aac_stereo_44k_128();
    let stream_b = test_fixtures::aac_stereo_48k_256();
    let stream_c = test_fixtures::aac_mono_44k_64();

    let (ref_al, ref_ar, _, _, _) = decode_all_adts_planar(&stream_a);
    let (ref_bl, ref_br, _, _, _) = decode_all_adts_planar(&stream_b);
    let (ref_cl, ref_cr, _, _, _) = decode_all_adts_planar(&stream_c);

    let streams = [&stream_a[..], &stream_b[..], &stream_c[..]];
    let mut decs = [AacDecoder::new(), AacDecoder::new(), AacDecoder::new()];
    let mut scratch = AacScratch::new();
    let mut positions = [0usize; 3];
    let mut out_l = [Vec::new(), Vec::new(), Vec::new()];
    let mut out_r = [Vec::new(), Vec::new(), Vec::new()];
    let mut l = [0.0f32; AAC_FRAME_SAMPLES];
    let mut r = [0.0f32; AAC_FRAME_SAMPLES];

    loop {
        let mut any = false;
        for i in 0..3 {
            if positions[i] < streams[i].len() {
                scratch.poison(0xa5);
                let info = decs[i].decode_adts_planar(
                    &mut scratch,
                    &streams[i][positions[i]..],
                    &mut l,
                    &mut r,
                );
                if info.status == AacStatus::NeedData || info.frame_bytes == 0 {
                    positions[i] = streams[i].len();
                } else {
                    assert_eq!(info.status, AacStatus::Ok);
                    positions[i] += info.frame_bytes;
                    out_l[i].extend_from_slice(&l[..info.samples_per_channel]);
                    out_r[i].extend_from_slice(&r[..info.samples_per_channel]);
                    any = true;
                }
            }
        }
        if !any {
            break;
        }
    }

    assert_f32_bits_eq(&out_l[0], &ref_al);
    assert_f32_bits_eq(&out_r[0], &ref_ar);
    assert_f32_bits_eq(&out_l[1], &ref_bl);
    assert_f32_bits_eq(&out_r[1], &ref_br);
    assert_f32_bits_eq(&out_l[2], &ref_cl);
    assert_f32_bits_eq(&out_r[2], &ref_cr);
}

#[cfg(has_dsp_arith)]
#[test]
fn decodes_embedded_aac_in_c674x_rtz_ftz_arithmetic() {
    let adts = test_fixtures::aac_stereo_48k_256();
    let (host_l, host_r, _, _, _) = decode_all_adts_planar(&adts);
    let (left_all, right_all) = decode_all_adts_planar_in_dsp_arithmetic(&adts);

    assert_matches_reference(
        "embedded-aac-dsp-rtz-ftz-256k",
        &left_all,
        &right_all,
        &host_l,
        &host_r,
    );
}

#[test]
fn damaged_truncated_unsupported_and_fuzzed_aac_never_trap_or_hang() {
    let valid = test_fixtures::aac_stereo_44k_128();
    let mut dec = AacDecoder::new();
    let mut scratch = AacScratch::new();
    let mut l = [0.0f32; AAC_FRAME_SAMPLES];
    let mut r = [0.0f32; AAC_FRAME_SAMPLES];

    // 1. Empty, tiny, all-zero, all-0xff buffers.
    for buf in [
        &[][..],
        &[0xff][..],
        &[0xff, 0xf1][..],
        &[0u8; 4096][..],
        &[0xffu8; 4096][..],
    ] {
        let info = dec.decode_adts_planar(&mut scratch, buf, &mut l, &mut r);
        assert_eq!(info.status, AacStatus::NeedData);
        assert_eq!(info.samples_per_channel, 0);
    }

    // 2. Non-LC ADTS profile (profile=0 Main) rejected cleanly as Unsupported.
    let mut non_lc = valid[..valid.len().min(512)].to_vec();
    non_lc[2] &= 0x3f; // profile = 0 (Main)
    let info = dec.decode_adts_planar(&mut scratch, &non_lc, &mut l, &mut r);
    assert_eq!(info.status, AacStatus::Unsupported);

    // 3. Deterministic bit-flip fuzzing over valid ADTS frames.
    let mut rng = Xorshift64::new(0xd1b5_4a32_d192_ed03);

    for _case in 0..80 {
        let mutated = rng.corrupt(&valid);
        dec.reset();
        let mut p = 0usize;
        let mut steps = 0usize;
        while p < mutated.len() && steps < 256 {
            let info = dec.decode_adts_planar(&mut scratch, &mutated[p..], &mut l, &mut r);
            if info.status == AacStatus::NeedData || info.frame_bytes == 0 {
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

#[test]
fn rejects_multiblock_adts_and_never_resyncs_onto_one() {
    // Arrange: two valid frames, the first rewritten to claim two raw data blocks (byte 6 low bits = 1).
    let valid = test_fixtures::aac_stereo_44k_128();
    let first_len = adts_frame_len(&valid);
    let second_len = adts_frame_len(&valid[first_len..]);
    let mut multiblock = valid[..first_len + second_len].to_vec();
    multiblock[6] |= 0x01;
    let mut prefixed = vec![0x00, 0x11, 0x22];
    prefixed.extend_from_slice(&multiblock);
    let mut dec = AacDecoder::new();
    let mut scratch = AacScratch::new();
    let mut l = [0.0f32; AAC_FRAME_SAMPLES];
    let mut r = [0.0f32; AAC_FRAME_SAMPLES];
    let mut pcm = vec![0u8; AAC_FRAME_SAMPLES * 6];

    // Act
    let planar = dec.decode_adts_planar(&mut scratch, &multiblock, &mut l, &mut r);
    dec.reset();
    let pcm24 = dec.decode_adts_pcm24(&mut scratch, &multiblock, &mut pcm);
    dec.reset();
    let resynced = dec.decode_adts_planar(&mut scratch, &prefixed, &mut l, &mut r);

    // Assert
    assert_eq!(
        (
            planar.status,
            planar.frame_bytes,
            planar.samples_per_channel
        ),
        (AacStatus::Unsupported, first_len, 0),
        "planar decode refuses the multiblock frame at offset 0"
    );
    assert_eq!(
        (pcm24.status, pcm24.frame_bytes, pcm24.samples_per_channel),
        (AacStatus::Unsupported, first_len, 0),
        "pcm24 decode refuses the multiblock frame at offset 0"
    );
    assert_eq!(
        (resynced.status, resynced.frame_offset, resynced.frame_bytes),
        (AacStatus::Ok, 3 + first_len, 3 + first_len + second_len),
        "a scan past garbage skips the multiblock header and syncs on the single-block frame after it"
    );
}

/// An ESC (codebook 11) escape: `prefix` ones, a zero, then `prefix + 4` bits of `word`.
struct Escape {
    prefix: u32,
    word: u32,
}

/// One case: a mono long window whose first spectral pair is `(16, 0)` with `escape`, and a pulse
/// of `pulse_amp` on that coefficient when present, and the status it must decode to.
struct EscapeCase {
    name: &'static str,
    escape: Escape,
    pulse_amp: Option<u32>,
    expected: AacStatus,
}

fn escape_frame(case: &EscapeCase) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.put(0, 3); // ID_SCE
    bw.put(0, 4);
    bw.put(100, 8); // global_gain
    bw.put(0, 1); // ics_info: reserved, ONLY_LONG, sine, max_sfb = 1, no prediction
    bw.put(0, 2);
    bw.put(0, 1);
    bw.put(1, 6);
    bw.put(0, 1);
    bw.put(11, 4); // section_data: ESC for 1 band
    bw.put(1, 5);
    bw.put(0, 1); // scalefactor: dpcm 0
    match case.pulse_amp {
        Some(amp) => {
            bw.put(1, 1); // pulse_data_present: 1 pulse at band 0, offset 0
            bw.put(0, 2);
            bw.put(0, 6);
            bw.put(0, 5);
            bw.put(amp, 4);
        }
        None => bw.put(0, 1),
    }
    bw.put(0, 1); // tns_data_present
    bw.put(0, 1); // gain_control_data_present
    bw.put(0b1_1100_0010, 9); // (16, 0)
    bw.put(0, 1); // positive sign
    bw.put((1 << case.escape.prefix) - 1, case.escape.prefix as u8);
    bw.put(0, 1);
    bw.put(case.escape.word, (case.escape.prefix + 4) as u8);
    bw.put(0, 4); // (0, 0)
    bw.put(7, 3); // ID_END
    make_adts(&bw.finish())
}

const ESCAPE_CASES: [EscapeCase; 6] = [
    EscapeCase {
        name: "the largest escape, 8191",
        escape: Escape {
            prefix: 8,
            word: 4095,
        },
        pulse_amp: None,
        expected: AacStatus::Ok,
    },
    EscapeCase {
        name: "an escape with 9 leading ones",
        escape: Escape { prefix: 9, word: 0 },
        pulse_amp: None,
        expected: AacStatus::BadFrame,
    },
    EscapeCase {
        name: "8190 and a pulse of 1, 8191",
        escape: Escape {
            prefix: 8,
            word: 4094,
        },
        pulse_amp: Some(1),
        expected: AacStatus::Ok,
    },
    EscapeCase {
        name: "8191 and a pulse of 1, 8192",
        escape: Escape {
            prefix: 8,
            word: 4095,
        },
        pulse_amp: Some(1),
        expected: AacStatus::BadFrame,
    },
    EscapeCase {
        name: "8191 and a pulse of 15, 8206",
        escape: Escape {
            prefix: 8,
            word: 4095,
        },
        pulse_amp: Some(15),
        expected: AacStatus::BadFrame,
    },
    EscapeCase {
        name: "an escape with 9 leading ones and a pulse",
        escape: Escape { prefix: 9, word: 0 },
        pulse_amp: Some(1),
        expected: AacStatus::BadFrame,
    },
];

/// ISO/IEC 14496-3 codes quantised magnitudes up to 8,191: an escape's prefix is at most 8 ones,
/// and a frame past either, through a long prefix or pulses, is refused rather than requantised
/// off the end of `mpeg_pow43`'s domain.
#[test]
fn rejects_escape_and_pulse_overflow_past_8191() {
    for case in &ESCAPE_CASES {
        let stream = escape_frame(case);
        let mut decoder = AacDecoder::new();
        let mut scratch = AacScratch::new();
        let mut left = [0.0f32; AAC_FRAME_SAMPLES];
        let mut right = [0.0f32; AAC_FRAME_SAMPLES];

        let info = decoder.decode_adts_planar(&mut scratch, &stream, &mut left, &mut right);

        assert_eq!(info.status, case.expected, "{}", case.name);
    }
}

#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_embedded_aac_fixtures_meet_24bit_iso_compliance() {
    let cases = [
        (
            "fixture-aac-44k-128k-stereo",
            test_fixtures::aac_stereo_44k_128(),
            true,
        ),
        (
            "fixture-aac-48k-256k-stereo",
            test_fixtures::aac_stereo_48k_256(),
            true,
        ),
        (
            "fixture-aac-44k-64k-mono",
            test_fixtures::aac_mono_44k_64(),
            false,
        ),
    ];

    for (name, adts, stereo) in cases {
        let (our_l, our_r, _, _, _) = decode_all_adts_planar(&adts);
        let (ref_l, ref_r) = ffmpeg_decode_adts(&adts, stereo);
        assert_matches_reference(name, &our_l, &our_r, &ref_l, &ref_r);
    }
}

#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_decodes_aac_lc_across_rates_bitrates_and_tools_to_24bit_iso_compliance() {
    let cases: &[(&str, u32, u32, &str, &[&str])] = &[
        (
            "ff-44k-256k-stereo",
            44_100,
            2,
            "256k",
            &["-aac_pns", "0", "-aac_tns", "1", "-aac_is", "1"],
        ),
        (
            "ff-44k-128k-stereo",
            44_100,
            2,
            "128k",
            &["-aac_pns", "0", "-aac_tns", "1", "-aac_is", "1"],
        ),
        (
            "ff-44k-64k-is-heavy",
            44_100,
            2,
            "64k",
            &["-aac_pns", "0", "-aac_tns", "1", "-aac_is", "1"],
        ),
        (
            "ff-48k-320k-stereo",
            48_000,
            2,
            "320k",
            &["-aac_pns", "0", "-aac_tns", "1"],
        ),
        ("ff-96k-320k-stereo", 96_000, 2, "320k", &["-aac_pns", "0"]),
        ("ff-32k-128k-stereo", 32_000, 2, "128k", &["-aac_pns", "0"]),
        ("ff-24k-64k-stereo", 24_000, 2, "64k", &["-aac_pns", "0"]),
        ("ff-22k-48k-stereo", 22_050, 2, "48k", &["-aac_pns", "0"]),
        ("ff-16k-48k-mono", 16_000, 1, "48k", &["-aac_pns", "0"]),
        ("ff-11k-32k-mono", 11_025, 1, "32k", &["-aac_pns", "0"]),
        ("ff-8k-24k-mono", 8_000, 1, "24k", &["-aac_pns", "0"]),
    ];

    for &(name, sr, ch, br, extra) in cases {
        let adts = ffmpeg_encode_adts("aac", sr, ch, br, extra);
        let (our_l, our_r, frames, got_sr, got_ch) = decode_all_adts_planar(&adts);
        assert!(frames >= 10, "{name}: expected >= 10 frames, got {frames}");
        assert_eq!(got_sr, sr, "{name}: sample rate mismatch");
        assert_eq!(got_ch, ch, "{name}: channel count mismatch");
        let (ref_l, ref_r) = ffmpeg_decode_adts(&adts, ch == 2);
        assert_matches_reference(name, &our_l, &our_r, &ref_l, &ref_r);
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires ffmpeg with Apple AudioToolbox (aac_at) in PATH"]
fn ffmpeg_decodes_apple_audiotoolbox_aac_lc_to_24bit_iso_compliance() {
    let cases: &[(&str, u32, u32, &str)] = &[
        ("apple-44k-256k-stereo", 44_100, 2, "256k"),
        ("apple-48k-192k-stereo", 48_000, 2, "192k"),
        ("apple-44k-128k-stereo", 44_100, 2, "128k"),
        ("apple-44k-96k-mono", 44_100, 1, "96k"),
    ];

    for &(name, sr, ch, br) in cases {
        let adts = ffmpeg_encode_adts("aac_at", sr, ch, br, &[]);
        let (our_l, our_r, frames, got_sr, got_ch) = decode_all_adts_planar(&adts);
        assert!(frames >= 10, "{name}: expected >= 10 frames, got {frames}");
        assert_eq!(got_sr, sr, "{name}: sample rate mismatch");
        assert_eq!(got_ch, ch, "{name}: channel count mismatch");
        let (ref_l, ref_r) = ffmpeg_decode_adts(&adts, ch == 2);
        assert_matches_reference(name, &our_l, &our_r, &ref_l, &ref_r);
    }
}

#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_decodes_pns_enabled_stream_with_matching_energy() {
    let adts = ffmpeg_encode_adts("aac", 44_100, 2, "64k", &["-aac_pns", "1", "-aac_is", "1"]);
    let (our_l, our_r, frames, sr, ch) = decode_all_adts_planar(&adts);
    let (ref_l, ref_r) = ffmpeg_decode_adts(&adts, true);
    assert!(frames >= 40);
    assert_eq!(sr, 44_100);
    assert_eq!(ch, 2);
    assert_eq!(our_l.len(), ref_l.len());

    let our_rms = stereo_rms(&our_l, &our_r);
    let ref_rms = stereo_rms(&ref_l, &ref_r);
    let rel_diff = (our_rms - ref_rms).abs() / ref_rms.max(1e-12);
    eprintln!("  [pns-64k] our_rms={our_rms:.6} ref_rms={ref_rms:.6} rel_diff={rel_diff:.4}");
    assert!(
        rel_diff < 0.02,
        "PNS stream RMS energy drifted too far: ours={our_rms} ref={ref_rms}"
    );
}

#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_pulse_data_and_fil_dse_elements_match_to_24bit_compliance() {
    let stream = build_pulse_fil_dse_stream();
    let (our_l, our_r, frames, sr, ch) = decode_all_adts_planar(&stream);
    assert_eq!(frames, 2);
    assert_eq!(sr, 44_100);
    assert_eq!(ch, 1);
    let (ref_l, ref_r) = ffmpeg_decode_adts(&stream, false);
    assert_matches_reference("pulse-fil-dse-synthetic", &our_l, &our_r, &ref_l, &ref_r);
}

#[cfg(has_dsp_arith)]
#[test]
#[ignore = "requires ffmpeg in PATH"]
fn ffmpeg_decodes_aac_to_24bit_iso_compliance_in_c674x_rtz_ftz_arithmetic() {
    let adts = ffmpeg_encode_adts("aac", 44_100, 2, "256k", &["-aac_pns", "0"]);
    let (ref_l, ref_r) = ffmpeg_decode_adts(&adts, true);
    let (left_all, right_all) = decode_all_adts_planar_in_dsp_arithmetic(&adts);

    assert_matches_reference(
        "aac-dsp-rtz-ftz-256k",
        &left_all,
        &right_all,
        &ref_l,
        &ref_r,
    );
}
