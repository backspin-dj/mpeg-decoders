// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Thomas Geraghty

//! Scaffolding shared by the MP3 and AAC test suites: ISO conformance limits, the reference PCM24
//! packer, the `ffmpeg` decode pipe, RMS and bit-exact comparisons, and the fuzz mutator.

use std::io::Write;
use std::process::{Command, Stdio};

/// ISO/IEC 11172-4 and 14496-4 full-compliance RMS limit: `2^-15 / sqrt(12) ≈ 8.81e-6` (-101.1 dBFS).
pub const ISO_24BIT_MAX_RMS: f64 = 1.0 / (32_768.0 * 3.464_101_615_137_754_4);
/// ISO/IEC 11172-4 and 14496-4 full-compliance peak sample error limit: `2^-14 ≈ 6.10e-5`.
pub const ISO_24BIT_MAX_PEAK: f64 = 1.0 / 16_384.0;

/// Reference full-scale signed 24-bit sample quantiser (`MPEG_PCM24_HEADROOM_SHIFT == 0`).
pub fn reference_pack_sample24(sample: f32) -> u32 {
    const SCALE: f32 = 8_388_608.0;
    const MOST: f32 = 0x7f_ffff as f32 / SCALE;
    const LEAST: f32 = -1.0;
    let number = if sample.is_nan() { 0.0 } else { sample };
    let under_most = if number < MOST { number } else { MOST };
    let clamped = if under_most > LEAST {
        under_most
    } else {
        LEAST
    };
    ((clamped * SCALE) as i32 as u32) & 0x00ff_ffff
}

/// Packs planar `left`/`right` into interleaved little-endian 24-bit stereo (`6` bytes per frame).
pub fn reference_pack_planes(left: &[f32], right: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(left.len() * 6);
    for (&l, &r) in left.iter().zip(right.iter()) {
        let lv = reference_pack_sample24(l);
        let rv = reference_pack_sample24(r);
        out.extend_from_slice(&lv.to_le_bytes()[..3]);
        out.extend_from_slice(&rv.to_le_bytes()[..3]);
    }
    out
}

/// Decodes `data` via `ffmpeg` into planar `(left, right)` f32le, mono duplicated into both.
/// `input_args` are the codec-specific input flags (`["-f", "aac"]`) placed before `-i`.
pub fn ffmpeg_decode_planar(
    input_args: &[&str],
    data: &[u8],
    stereo: bool,
) -> (Vec<f32>, Vec<f32>) {
    let channels = if stereo { "2" } else { "1" };
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error"])
        .args(input_args)
        .args(["-i", "pipe:0", "-f", "f32le", "-ac", channels, "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ffmpeg must be installed for differential tests");

    let input = data.to_vec();
    let mut stdin = child.stdin.take().expect("stdin piped");
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&input);
    });
    let output = child.wait_with_output().expect("wait for ffmpeg");
    writer.join().expect("stdin writer thread");
    assert!(
        output.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout.len() % 4, 0);

    let samples: Vec<f32> = output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();

    if stereo {
        let mut l = Vec::with_capacity(samples.len() / 2);
        let mut r = Vec::with_capacity(samples.len() / 2);
        for &[left, right] in samples.as_chunks::<2>().0 {
            l.push(left);
            r.push(right);
        }
        (l, r)
    } else {
        (samples.clone(), samples)
    }
}

/// RMS over both channels, asserting every sample is finite.
pub fn stereo_rms(left: &[f32], right: &[f32]) -> f64 {
    let sum_squares: f64 = left
        .iter()
        .chain(right.iter())
        .map(|&sample| {
            assert!(sample.is_finite(), "non-finite output sample");
            f64::from(sample) * f64::from(sample)
        })
        .sum();
    (sum_squares / (2.0 * left.len() as f64)).sqrt()
}

/// Asserts two sample slices are identical bit for bit (unlike `==`, `-0.0` differs from `+0.0`).
pub fn assert_f32_bits_eq(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "sample count mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "sample {i}: {a} != {e}");
    }
}

/// Deterministic xorshift64 generator for reproducible fuzz mutations.
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u32(&mut self) -> u32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 32) as u32
    }

    /// Returns a copy of `valid` with 1 to 64 random bytes XORed with random masks.
    pub fn corrupt(&mut self, valid: &[u8]) -> Vec<u8> {
        let mut mutated = valid.to_vec();
        let flips = 1 + (self.next_u32() as usize % 64);
        for _ in 0..flips {
            let idx = self.next_u32() as usize % mutated.len();
            mutated[idx] ^= (self.next_u32() & 0xff) as u8;
        }
        mutated
    }
}
