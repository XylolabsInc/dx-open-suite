// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Copied by sync.py.

pub const LANES: usize = 16;

pub fn exp_cephes(x: f32) -> f32 {
    let x = if x > -87.3 { x } else { -87.3 };
    let x = if x < 88.3 { x } else { 88.3 };
    exp_cephes_normal(x)
}

pub(crate) fn exp_cephes_normal(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(0.693_359_375, x);
    let r = (-n).mul_add(-2.121_944_40e-4, r);
    let mut y = 1.987_569_150_0e-4_f32;
    y = y.mul_add(r, 1.398_199_950_7e-3);
    y = y.mul_add(r, 8.333_451_907_3e-3);
    y = y.mul_add(r, 4.166_579_589_4e-2);
    y = y.mul_add(r, 1.666_666_545_9e-1);
    y = y.mul_add(r, 5.000_000_120_1e-1);
    // 2^n for the integral n in [-126, 127]: adding 1.5 * 2^23 leaves n exactly in the low
    // mantissa bits, which avoids a saturating float-to-int conversion (that one does not
    // vectorise). Same bits as `(n as i32 + 127) << 23`.
    let bits = (n + 12_582_912.0).to_bits().wrapping_sub(0x4B40_0000 - 127) << 23;
    y.mul_add(r * r, r + 1.0) * f32::from_bits(bits)
}

pub fn hsum8(v: [f32; 8]) -> f32 {
    let lo = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
    (lo[0] + lo[2]) + (lo[1] + lo[3])
}

pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}
