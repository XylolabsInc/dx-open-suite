// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Copied by sync.py.

const INPUT_INV: f32 = 127.498_05; // exactly 127.498046875

const INPUT_OFF: f32 = -0.501_937_87; // exactly -0.5019378662109375

const FP24_F64_SHIFT: i32 = 37;

const FP24_F64_MASK: u64 = (1u64 << FP24_F64_SHIFT) - 1;

fn fp24_trunc(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & !0xff)
}

fn fp24_round(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(bits.wrapping_add(0x7f + ((bits >> 8) & 1)) & !0xff)
}

fn fp24_mul(a: f32, b: f32) -> f32 {
    let bits = (f64::from(a) * f64::from(b)).to_bits();
    let bias = (FP24_F64_MASK >> 1) + ((bits >> FP24_F64_SHIFT) & 1);
    f64::from_bits(bits.wrapping_add(bias) & !FP24_F64_MASK) as f32
}

fn encode_byte(value: f32) -> u8 {
    value.round_ties_even().clamp(-128.0, 127.0) as i8 as u8
}

pub(crate) fn device_input_q(v: f32) -> u8 {
    encode_byte(fp24_round(fp24_mul(fp24_trunc(v), INPUT_INV) + INPUT_OFF))
}
