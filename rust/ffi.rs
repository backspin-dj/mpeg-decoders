// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Thomas Geraghty

//! Isolated FFI bindings to the C11 MPEG audio decoders (`include/mp3.h`, `include/aac.h`, `include/mpeg_pow43.h`).

#![expect(
    unsafe_code,
    reason = "FFI declarations and layout bindings for the C11 MPEG audio decoders"
)]

pub(crate) const MP3_MAX_FRAME_SAMPLES: usize = 1152;
pub(crate) const MP3_RESERVOIR_BUF_BYTES: usize = 512;
pub(crate) const MP3_MAX_PAYLOAD_BYTES: usize = 2304;
pub(crate) const MP3_MAINDATA_GUARD_BYTES: usize = 16;

pub(crate) const MP3_STATUS_OK: u32 = 0;
pub(crate) const MP3_STATUS_NEED_DATA: u32 = 1;
pub(crate) const MP3_STATUS_LOST_FRAME: u32 = 2;
pub(crate) const MP3_STATUS_BAD_FRAME: u32 = 3;

#[repr(C, align(8))]
pub(crate) struct MpegMp3State {
    pub(crate) mdct_overlap: [[f32; 9 * 32]; 2],
    pub(crate) qmf_state: [[f32; 64]; 16],
    pub(crate) qmf_head: u32,
    pub(crate) reserv: u32,
    pub(crate) free_format_bytes: u32,
    pub(crate) header: [u8; 4],
    pub(crate) reserv_buf: [u8; MP3_RESERVOIR_BUF_BYTES],
    pub(crate) prev_active_bands: [u8; 2],
    pub(crate) pad: [u8; 6],
}

#[repr(C, align(8))]
pub(crate) struct MpegMp3Scratch {
    pub(crate) maindata:
        [u8; MP3_RESERVOIR_BUF_BYTES + MP3_MAX_PAYLOAD_BYTES + MP3_MAINDATA_GUARD_BYTES],
    pub(crate) grbuf: [[f32; 576]; 2],
    pub(crate) work: [f32; 576],
    pub(crate) scf: [f32; 40],
    pub(crate) ist_pos: [[u8; 40]; 2],
}

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MpegMp3FrameInfo {
    pub(crate) frame_bytes: u32,
    pub(crate) frame_offset: u32,
    pub(crate) samples_per_channel: u32,
    pub(crate) channels: u32,
    pub(crate) sample_rate_hz: u32,
    pub(crate) bitrate_kbps: u32,
    pub(crate) status: u32,
    pub(crate) reserved: u32,
}

unsafe extern "C" {
    pub(crate) fn mpeg_mp3_init(state: *mut MpegMp3State);

    pub(crate) fn mpeg_mp3_decode_planar(
        state: *mut MpegMp3State,
        scratch: *mut MpegMp3Scratch,
        mp3: *const u8,
        mp3_bytes: u32,
        left: *mut f32,
        right: *mut f32,
        info: *mut MpegMp3FrameInfo,
    ) -> u32;

    pub(crate) fn mpeg_mp3_decode_pcm24(
        state: *mut MpegMp3State,
        scratch: *mut MpegMp3Scratch,
        mp3: *const u8,
        mp3_bytes: u32,
        pcm_out: *mut u8,
        info: *mut MpegMp3FrameInfo,
    ) -> u32;

    #[cfg(all(test, has_dsp_arith))]
    pub(crate) fn mpeg_mp3_decode_planar_in_dsp_arithmetic(
        state: *mut MpegMp3State,
        scratch: *mut MpegMp3Scratch,
        mp3: *const u8,
        mp3_bytes: u32,
        left: *mut f32,
        right: *mut f32,
        info: *mut MpegMp3FrameInfo,
    ) -> u32;

    pub(crate) fn mpeg_aac_init(state: *mut MpegAacState);

    pub(crate) fn mpeg_aac_decode_adts_planar(
        state: *mut MpegAacState,
        scratch: *mut MpegAacScratch,
        adts: *const u8,
        adts_bytes: u32,
        left: *mut f32,
        right: *mut f32,
        info: *mut MpegAacFrameInfo,
    ) -> u32;

    pub(crate) fn mpeg_aac_decode_adts_pcm24(
        state: *mut MpegAacState,
        scratch: *mut MpegAacScratch,
        adts: *const u8,
        adts_bytes: u32,
        pcm_out: *mut u8,
        info: *mut MpegAacFrameInfo,
    ) -> u32;

    pub(crate) fn mpeg_aac_decode_raw_planar(
        state: *mut MpegAacState,
        scratch: *mut MpegAacScratch,
        payload: *const u8,
        payload_bytes: u32,
        sr_index: u32,
        left: *mut f32,
        right: *mut f32,
        info: *mut MpegAacFrameInfo,
    ) -> u32;

    #[cfg(all(test, has_dsp_arith))]
    pub(crate) fn mpeg_aac_decode_adts_planar_in_dsp_arithmetic(
        state: *mut MpegAacState,
        scratch: *mut MpegAacScratch,
        adts: *const u8,
        adts_bytes: u32,
        left: *mut f32,
        right: *mut f32,
        info: *mut MpegAacFrameInfo,
    ) -> u32;

    /// `mpeg_pow43`'s fallback reciprocals, `1 / (64 * k)` for `k = 16..=128` (`src/mpeg_pow43.c`).
    #[cfg(test)]
    #[link_name = "mpeg_pow43_reciprocals"]
    pub(crate) static MPEG_POW43_RECIPROCALS: [f32; MPEG_POW43_RECIPROCALS_LEN];
}

/// The first `k` of `MPEG_POW43_RECIPROCALS` and their count (`include/mpeg_pow43.h`).
#[cfg(test)]
pub(crate) const MPEG_POW43_RECIPROCALS_FIRST: u32 = 16;
#[cfg(test)]
pub(crate) const MPEG_POW43_RECIPROCALS_LEN: usize = 113;

pub(crate) const AAC_FRAME_SAMPLES: usize = 1024;
pub(crate) const AAC_MAX_GROUPS: usize = 8;
pub(crate) const AAC_MAX_SFB: usize = 52;
pub(crate) const AAC_MAX_TNS_ORDER: usize = 20;

pub(crate) const AAC_STATUS_OK: u32 = 0;
pub(crate) const AAC_STATUS_NEED_DATA: u32 = 1;
pub(crate) const AAC_STATUS_BAD_FRAME: u32 = 2;
pub(crate) const AAC_STATUS_UNSUPPORTED: u32 = 3;

#[repr(C, align(8))]
pub(crate) struct MpegAacState {
    pub(crate) overlap: [[f32; AAC_FRAME_SAMPLES]; 2],
    pub(crate) pns_seed: u32,
    pub(crate) prev_window_shape: [u8; 2],
    pub(crate) reserved: [u8; 2],
}

#[repr(C)]
pub(crate) struct MpegAacTnsFilter {
    pub(crate) length: u8,
    pub(crate) order: u8,
    pub(crate) direction: u8,
    pub(crate) pad: u8,
    pub(crate) lpc: [f32; AAC_MAX_TNS_ORDER],
}

/// `union mpeg_aac_transform`: the IMDCT's FFT workspace, or a pulsed long window's quantised coefficients.
#[repr(C)]
pub(crate) union MpegAacTransform {
    pub(crate) fft_buf: [f32; AAC_FRAME_SAMPLES],
    pub(crate) quant: [i16; AAC_FRAME_SAMPLES],
}

#[repr(C, align(8))]
pub(crate) struct MpegAacScratch {
    pub(crate) spec: [[f32; AAC_FRAME_SAMPLES]; 2],
    pub(crate) out: [[f32; AAC_FRAME_SAMPLES]; 2],
    pub(crate) transform: MpegAacTransform,
    pub(crate) tns_filt: [[MpegAacTnsFilter; AAC_MAX_GROUPS]; 2],
    pub(crate) sf: [[[i16; AAC_MAX_SFB]; AAC_MAX_GROUPS]; 2],
    pub(crate) sect_cb: [[[u8; AAC_MAX_SFB]; AAC_MAX_GROUPS]; 2],
    pub(crate) ms_used: [[u8; AAC_MAX_SFB]; AAC_MAX_GROUPS],
    pub(crate) tns_n_filt: [[u8; AAC_MAX_GROUPS]; 2],
    pub(crate) group_len: [[u8; AAC_MAX_GROUPS]; 2],
    pub(crate) window_sequence: [u8; 2],
    pub(crate) window_shape: [u8; 2],
    pub(crate) max_sfb: [u8; 2],
    pub(crate) num_window_groups: [u8; 2],
    pub(crate) pulse_present: [u8; 2],
    pub(crate) pulse_num: [u8; 2],
    pub(crate) pulse_start_sfb: [u8; 2],
    pub(crate) ms_mask_present: u8,
    pub(crate) common_window: u8,
    pub(crate) pulse_offset: [[u8; 4]; 2],
    pub(crate) pulse_amp: [[u8; 4]; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MpegAacFrameInfo {
    pub(crate) frame_bytes: u32,
    pub(crate) frame_offset: u32,
    pub(crate) samples_per_channel: u32,
    pub(crate) channels: u32,
    pub(crate) sample_rate_hz: u32,
    pub(crate) status: u32,
}
