// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Thomas Geraghty

//! Safe Rust bindings for the strict C11 MP3 (MPEG-1/2/2.5 Layer III) and AAC-LC audio decoders.
//!
//! The underlying C11 library (`include/` and `src/`) is designed for embedded DSPs and real-time audio pipelines:
//! zero heap allocations, zero mutable globals, pointer-free per-stream state, and a caller-owned
//! scratch workspace that can be shared across any number of active streams.
//!
//! # Decoders
//!
//! - [`Mp3Decoder`] decodes MPEG-1, MPEG-2, and MPEG-2.5 Layer III mono/stereo streams into planar
//!   `f32` buffers ([`Mp3Decoder::decode_planar`]) or interleaved signed 24-bit little-endian
//!   stereo PCM ([`Mp3Decoder::decode_pcm24`]).
//! - [`AacDecoder`] decodes mono/stereo MPEG-2/4 AAC-LC streams framed as ADTS
//!   ([`AacDecoder::decode_adts_planar`], [`AacDecoder::decode_adts_pcm24`]) or raw
//!   `raw_data_block()` access units ([`AacDecoder::decode_raw_planar`]).
//!
//! # Example
//!
//! ```
//! use backspin_mpeg_decoders::{MP3_MAX_FRAME_SAMPLES, Mp3Decoder, Mp3Scratch, Mp3Status};
//!
//! let mut decoder = Mp3Decoder::new();
//! let mut scratch = Mp3Scratch::new();
//! let mut left = [0.0f32; MP3_MAX_FRAME_SAMPLES];
//! let mut right = [0.0f32; MP3_MAX_FRAME_SAMPLES];
//!
//! // Empty input cleanly reports `NeedData`.
//! let info = decoder.decode_planar(&mut scratch, &[], &mut left, &mut right);
//! assert_eq!(info.status, Mp3Status::NeedData);
//! assert_eq!(info.samples_per_channel, 0);
//! ```

#![expect(
    unsafe_code,
    reason = "Safe wrapper delegating validated buffers to the C11 MPEG decoder entry points"
)]

mod ffi;

#[cfg(test)]
mod aac_tests;
#[cfg(test)]
mod mp3_tests;
#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
mod test_support;

/// Maximum decoded PCM samples per channel in one MP3 Layer III frame (1,152 for MPEG-1).
pub const MP3_MAX_FRAME_SAMPLES: usize = ffi::MP3_MAX_FRAME_SAMPLES;

/// Decoded PCM samples per channel in one AAC-LC frame (1,024).
pub const AAC_FRAME_SAMPLES: usize = ffi::AAC_FRAME_SAMPLES;

/// Status of a single MP3 frame decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mp3Status {
    /// A complete Layer III frame was decoded into the output buffer.
    Ok,
    /// No complete valid Layer III frame was found in the input slice.
    NeedData,
    /// A valid frame header was found, but the bit reservoir held fewer bytes than required
    /// (`main_data_begin`); the output buffer was filled with clean silence.
    LostFrame,
    /// A frame header was found, but its side information or payload was malformed; the decoder
    /// state was reset and the output buffer was filled with clean silence.
    BadFrame,
}

/// Metadata reported for one MP3 decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mp3FrameInfo {
    /// Total input bytes consumed (leading skipped bytes plus frame length).
    pub frame_bytes: usize,
    /// Byte offset within the input slice where the frame header began.
    pub frame_offset: usize,
    /// Decoded (or concealed silent) samples per channel: `0`, `576`, or `1152`.
    pub samples_per_channel: usize,
    /// Channel count encoded in the frame: `1` (mono) or `2` (stereo).
    pub channels: u32,
    /// Output sample rate in Hz (`8_000` to `48_000`).
    pub sample_rate_hz: u32,
    /// Encoded frame bitrate in kbps (`0` for free-format frames).
    pub bitrate_kbps: u32,
    /// Decode status code.
    pub status: Mp3Status,
}

impl From<ffi::MpegMp3FrameInfo> for Mp3FrameInfo {
    fn from(raw: ffi::MpegMp3FrameInfo) -> Self {
        let status = match raw.status {
            ffi::MP3_STATUS_OK => Mp3Status::Ok,
            ffi::MP3_STATUS_NEED_DATA => Mp3Status::NeedData,
            ffi::MP3_STATUS_LOST_FRAME => Mp3Status::LostFrame,
            ffi::MP3_STATUS_BAD_FRAME => Mp3Status::BadFrame,
            other => unreachable!("unexpected C status code: {other}"),
        };
        Self {
            frame_bytes: raw.frame_bytes as usize,
            frame_offset: raw.frame_offset as usize,
            samples_per_channel: raw.samples_per_channel as usize,
            channels: raw.channels,
            sample_rate_hz: raw.sample_rate_hz,
            bitrate_kbps: raw.bitrate_kbps,
            status,
        }
    }
}

/// Shared per-call scratch workspace passed into [`Mp3Decoder`] calls (9,984 bytes, 8-byte aligned).
///
/// Carries no state between frames; a single instance may be reused across any number of
/// [`Mp3Decoder`] streams.
pub struct Mp3Scratch {
    raw: Box<ffi::MpegMp3Scratch>,
}

impl Mp3Scratch {
    /// Allocates a zero-initialised MP3 scratch workspace.
    pub fn new() -> Self {
        // SAFETY: `MpegMp3Scratch` is plain old data (`u8`/`f32` arrays), valid when all-zero.
        let raw = unsafe { alloc_zeroed_box() };
        Self { raw }
    }

    /// Fills the entire scratch workspace with a non-zero poison byte to verify decoders carry no
    /// hidden state in scratch across frames or streams.
    #[cfg(test)]
    pub(crate) fn poison(&mut self, byte: u8) {
        // SAFETY: `MpegMp3Scratch` is plain old data with no invariants.
        unsafe {
            core::ptr::write_bytes(
                (&raw mut *self.raw).cast::<u8>(),
                byte,
                core::mem::size_of::<ffi::MpegMp3Scratch>(),
            );
        }
    }
}

impl Default for Mp3Scratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-stream persistent MP3 Layer III decoder state (6,936 bytes, 8-byte aligned, pointer-free).
pub struct Mp3Decoder {
    raw: Box<ffi::MpegMp3State>,
}

impl Mp3Decoder {
    /// Creates and initialises a new MP3 decoder state.
    pub fn new() -> Self {
        // SAFETY: `MpegMp3State` is plain old data (`u8`/`u32`/`f32` arrays), valid when all-zero.
        let mut raw: Box<ffi::MpegMp3State> = unsafe { alloc_zeroed_box() };
        // SAFETY: `raw` is a valid aligned pointer to `MpegMp3State`.
        unsafe { ffi::mpeg_mp3_init(&raw mut *raw) };
        Self { raw }
    }

    /// Resets the decoder state (IMDCT overlap, QMF ring buffer, and bit reservoir) for a new stream.
    pub fn reset(&mut self) {
        // SAFETY: `self.raw` is a valid aligned pointer to `MpegMp3State`.
        unsafe { ffi::mpeg_mp3_init(&raw mut *self.raw) };
    }

    /// Probes the next frame header without running audio synthesis.
    ///
    /// # Panics
    ///
    /// Panics if `input.len()` exceeds `u32::MAX`.
    pub fn probe_frame(&mut self, scratch: &mut Mp3Scratch, input: &[u8]) -> Mp3FrameInfo {
        let mut info = ffi::MpegMp3FrameInfo::default();
        let len = u32::try_from(input.len()).expect("input slice fits in u32");
        // SAFETY: `left`/`right` are null (probe mode); pointers to state/scratch/input/info are valid.
        unsafe {
            ffi::mpeg_mp3_decode_planar(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                input.as_ptr(),
                len,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                &raw mut info,
            );
        }
        info.into()
    }

    /// Decodes one Layer III frame into planar `f32` buffers at nominal `[-1.0, +1.0]`.
    ///
    /// Mono frames duplicate the decoded channel into both `left` and `right`. The valid output
    /// range is `0..info.samples_per_channel` (`0`, `576`, or `1152`).
    ///
    /// # Panics
    ///
    /// Panics if `input.len()` exceeds `u32::MAX`.
    pub fn decode_planar(
        &mut self,
        scratch: &mut Mp3Scratch,
        input: &[u8],
        left: &mut [f32; MP3_MAX_FRAME_SAMPLES],
        right: &mut [f32; MP3_MAX_FRAME_SAMPLES],
    ) -> Mp3FrameInfo {
        let mut info = ffi::MpegMp3FrameInfo::default();
        let len = u32::try_from(input.len()).expect("input slice fits in u32");
        // SAFETY: all pointers are valid, properly aligned, and output arrays hold 1,152 floats each.
        unsafe {
            ffi::mpeg_mp3_decode_planar(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                input.as_ptr(),
                len,
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                &raw mut info,
            );
        }
        info.into()
    }

    /// Decodes one Layer III frame directly into interleaved signed 24-bit little-endian stereo
    /// PCM (`6` bytes per sample frame: `L24` followed by `R24`).
    ///
    /// Full-scale nominal `[-1.0, +1.0)` maps to `[-2^23, 2^23 - 1]` (clamped, NaN mapped to `0`,
    /// truncated toward zero). Mono frames are duplicated into both left and right channels.
    /// Writes `info.samples_per_channel * 6` bytes into `pcm_out`.
    ///
    /// # Panics
    ///
    /// Panics if `pcm_out.len() < MP3_MAX_FRAME_SAMPLES * 6` (6,912 bytes) or if `input.len()`
    /// exceeds `u32::MAX`.
    pub fn decode_pcm24(
        &mut self,
        scratch: &mut Mp3Scratch,
        input: &[u8],
        pcm_out: &mut [u8],
    ) -> Mp3FrameInfo {
        assert!(
            pcm_out.len() >= MP3_MAX_FRAME_SAMPLES * 6,
            "PCM24 output buffer must hold at least 1152 stereo 24-bit frames (6,912 bytes)"
        );
        let mut info = ffi::MpegMp3FrameInfo::default();
        let len = u32::try_from(input.len()).expect("input slice fits in u32");
        // SAFETY: all pointers are valid and `pcm_out` holds at least 6,912 bytes.
        unsafe {
            ffi::mpeg_mp3_decode_pcm24(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                input.as_ptr(),
                len,
                pcm_out.as_mut_ptr(),
                &raw mut info,
            );
        }
        info.into()
    }

    #[cfg(all(test, has_dsp_arith))]
    pub(crate) fn decode_planar_in_dsp_arithmetic(
        &mut self,
        scratch: &mut Mp3Scratch,
        input: &[u8],
        left: &mut [f32; MP3_MAX_FRAME_SAMPLES],
        right: &mut [f32; MP3_MAX_FRAME_SAMPLES],
    ) -> Mp3FrameInfo {
        let mut info = ffi::MpegMp3FrameInfo::default();
        let len = u32::try_from(input.len()).expect("input slice fits in u32");
        // SAFETY: all pointers are valid, properly aligned, and output arrays hold 1,152 floats each.
        let ran = unsafe {
            ffi::mpeg_mp3_decode_planar_in_dsp_arithmetic(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                input.as_ptr(),
                len,
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                &raw mut info,
            )
        };
        assert_eq!(ran, 1, "host refused FE_TOWARDZERO rounding");
        info.into()
    }
}

impl Default for Mp3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Status of a single AAC-LC frame decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AacStatus {
    /// A complete 1,024-sample AAC-LC frame was decoded into the output buffer.
    Ok,
    /// No complete ADTS frame was found in the input slice.
    NeedData,
    /// The bitstream payload was malformed or exceeded AAC-LC syntax limits.
    BadFrame,
    /// The stream uses an unsupported profile, multi-block ADTS frame, or channel configuration.
    Unsupported,
}

/// Metadata reported for one AAC-LC decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AacFrameInfo {
    /// Total input bytes consumed (leading skipped bytes plus frame length).
    pub frame_bytes: usize,
    /// Byte offset within the input slice where the ADTS sync header began (`0` for raw AU calls).
    pub frame_offset: usize,
    /// Decoded samples per channel (`1024` on [`AacStatus::Ok`], `0` otherwise).
    pub samples_per_channel: usize,
    /// Channel count decoded: `1` (mono) or `2` (stereo).
    pub channels: u32,
    /// Output sample rate in Hz (`7_350` to `96_000`).
    pub sample_rate_hz: u32,
    /// Decode status code.
    pub status: AacStatus,
}

impl From<ffi::MpegAacFrameInfo> for AacFrameInfo {
    fn from(raw: ffi::MpegAacFrameInfo) -> Self {
        let status = match raw.status {
            ffi::AAC_STATUS_OK => AacStatus::Ok,
            ffi::AAC_STATUS_NEED_DATA => AacStatus::NeedData,
            ffi::AAC_STATUS_BAD_FRAME => AacStatus::BadFrame,
            ffi::AAC_STATUS_UNSUPPORTED => AacStatus::Unsupported,
            other => unreachable!("unexpected C status code: {other}"),
        };
        Self {
            frame_bytes: raw.frame_bytes as usize,
            frame_offset: raw.frame_offset as usize,
            samples_per_channel: raw.samples_per_channel as usize,
            channels: raw.channels,
            sample_rate_hz: raw.sample_rate_hz,
            status,
        }
    }
}

/// Reusable scratch workspace shared across any number of [`AacDecoder`] streams (24,800 bytes,
/// 8-byte aligned).
pub struct AacScratch {
    raw: Box<ffi::MpegAacScratch>,
}

impl AacScratch {
    /// Allocates a zero-initialised AAC scratch workspace.
    pub fn new() -> Self {
        // SAFETY: `MpegAacScratch` is plain old data (`u8`/`i16`/`f32` arrays and a union of them),
        // valid when all-zero.
        let raw = unsafe { alloc_zeroed_box() };
        Self { raw }
    }

    /// Fills the entire scratch workspace with a non-zero poison byte to prove decoders carry no
    /// hidden state in scratch across frames or streams.
    #[cfg(test)]
    pub(crate) fn poison(&mut self, byte: u8) {
        // SAFETY: `MpegAacScratch` is plain old data with no invariants.
        unsafe {
            core::ptr::write_bytes(
                (&raw mut *self.raw).cast::<u8>(),
                byte,
                core::mem::size_of::<ffi::MpegAacScratch>(),
            );
        }
    }
}

impl Default for AacScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-stream persistent AAC-LC decoder state (8,200 bytes, pointer-free, 8-byte aligned).
pub struct AacDecoder {
    raw: Box<ffi::MpegAacState>,
}

impl AacDecoder {
    /// Creates and initialises a new AAC-LC decoder state.
    pub fn new() -> Self {
        // SAFETY: `MpegAacState` is plain old data (`u8`/`u32`/`f32` arrays), valid when all-zero.
        let mut raw: Box<ffi::MpegAacState> = unsafe { alloc_zeroed_box() };
        // SAFETY: `raw` points to valid, aligned `MpegAacState`.
        unsafe {
            ffi::mpeg_aac_init(&raw mut *raw);
        }
        Self { raw }
    }

    /// Resets persistent overlap-add history, window shapes, and the deterministic PNS PRNG seed.
    pub fn reset(&mut self) {
        // SAFETY: `self.raw` points to valid, aligned `MpegAacState`.
        unsafe {
            ffi::mpeg_aac_init(&raw mut *self.raw);
        }
    }

    /// Decodes one ADTS-framed AAC-LC frame into planar stereo `f32` buffers (`1,024` samples each)
    /// at nominal `[-1.0, +1.0]`. Mono streams are duplicated into both `left` and `right`.
    ///
    /// # Panics
    ///
    /// Panics if `input.len()` exceeds `u32::MAX`.
    pub fn decode_adts_planar(
        &mut self,
        scratch: &mut AacScratch,
        input: &[u8],
        left: &mut [f32; AAC_FRAME_SAMPLES],
        right: &mut [f32; AAC_FRAME_SAMPLES],
    ) -> AacFrameInfo {
        let mut info = ffi::MpegAacFrameInfo::default();
        let len = u32::try_from(input.len()).expect("input slice fits in u32");
        // SAFETY: all pointers are valid, properly aligned, and output arrays hold 1,024 floats each.
        unsafe {
            ffi::mpeg_aac_decode_adts_planar(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                input.as_ptr(),
                len,
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                &raw mut info,
            );
        }
        info.into()
    }

    /// Decodes one ADTS-framed AAC-LC frame directly into interleaved signed 24-bit little-endian
    /// stereo PCM (`6` bytes per sample frame: `L24` followed by `R24`).
    ///
    /// Full-scale nominal `[-1.0, +1.0)` maps to `[-2^23, 2^23 - 1]` (clamped, NaN mapped to `0`,
    /// truncated toward zero). Mono frames are duplicated into both left and right channels.
    ///
    /// # Panics
    ///
    /// Panics if `pcm_out.len() < AAC_FRAME_SAMPLES * 6` (6,144 bytes) or if `input.len()` exceeds
    /// `u32::MAX`.
    pub fn decode_adts_pcm24(
        &mut self,
        scratch: &mut AacScratch,
        input: &[u8],
        pcm_out: &mut [u8],
    ) -> AacFrameInfo {
        assert!(
            pcm_out.len() >= AAC_FRAME_SAMPLES * 6,
            "PCM24 output buffer must hold at least 1024 stereo 24-bit frames (6,144 bytes)"
        );
        let mut info = ffi::MpegAacFrameInfo::default();
        let len = u32::try_from(input.len()).expect("input slice fits in u32");
        // SAFETY: all pointers are valid and `pcm_out` holds at least 6,144 bytes.
        unsafe {
            ffi::mpeg_aac_decode_adts_pcm24(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                input.as_ptr(),
                len,
                pcm_out.as_mut_ptr(),
                &raw mut info,
            );
        }
        info.into()
    }

    /// Decodes one raw `raw_data_block()` payload (no ADTS header, e.g. from MP4/M4A) for ISO
    /// sampling frequency index `sr_index` (`0..=12`, where `3` = 48 kHz and `4` = 44.1 kHz).
    ///
    /// # Panics
    ///
    /// Panics if `payload.len()` exceeds `u32::MAX`.
    pub fn decode_raw_planar(
        &mut self,
        scratch: &mut AacScratch,
        payload: &[u8],
        sr_index: u32,
        left: &mut [f32; AAC_FRAME_SAMPLES],
        right: &mut [f32; AAC_FRAME_SAMPLES],
    ) -> AacFrameInfo {
        let mut info = ffi::MpegAacFrameInfo::default();
        let len = u32::try_from(payload.len()).expect("payload slice fits in u32");
        // SAFETY: all pointers are valid, properly aligned, and output arrays hold 1,024 floats each.
        unsafe {
            ffi::mpeg_aac_decode_raw_planar(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                payload.as_ptr(),
                len,
                sr_index,
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                &raw mut info,
            );
        }
        info.into()
    }

    #[cfg(all(test, has_dsp_arith))]
    pub(crate) fn decode_adts_planar_in_dsp_arithmetic(
        &mut self,
        scratch: &mut AacScratch,
        input: &[u8],
        left: &mut [f32; AAC_FRAME_SAMPLES],
        right: &mut [f32; AAC_FRAME_SAMPLES],
    ) -> AacFrameInfo {
        let mut info = ffi::MpegAacFrameInfo::default();
        let len = u32::try_from(input.len()).expect("input slice fits in u32");
        // SAFETY: all pointers are valid, properly aligned, and output arrays hold 1,024 floats each.
        let ran = unsafe {
            ffi::mpeg_aac_decode_adts_planar_in_dsp_arithmetic(
                &raw mut *self.raw,
                &raw mut *scratch.raw,
                input.as_ptr(),
                len,
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                &raw mut info,
            )
        };
        assert_eq!(ran, 1, "host refused FE_TOWARDZERO rounding");
        info.into()
    }
}

impl Default for AacDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Allocates a zero-filled `T` directly on the heap, so large C records are never built on the stack.
///
/// # Safety
///
/// The all-zero bit pattern must be a valid `T`.
unsafe fn alloc_zeroed_box<T>() -> Box<T> {
    let mut uninit = Box::<T>::new_uninit();
    // SAFETY: `uninit` points to one writable, properly aligned `T`.
    unsafe { uninit.as_mut_ptr().write_bytes(0, 1) };
    // SAFETY: the caller guarantees all-zero bytes are a valid `T`, and they were just written.
    unsafe { uninit.assume_init() }
}
