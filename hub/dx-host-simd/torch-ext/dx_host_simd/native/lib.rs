// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#![allow(dead_code)]

mod host_simd;
mod kernels;
mod pack;
mod quant;
mod vlm {
    pub(crate) mod math;
}

use std::slice::{from_raw_parts, from_raw_parts_mut};

// Buffers are validated and held alive by the Python binding. All writable
// buffers have separate storage from the inputs.
#[unsafe(no_mangle)]
unsafe extern "C" fn dot(a: *const f32, b: *const f32, width: usize) -> f32 {
    let (a, b) = unsafe { (from_raw_parts(a, width), from_raw_parts(b, width)) };
    host_simd::dot_f32_fast(a, b)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn dot_bf16(a: *const f32, b: *const u16, width: usize) -> f32 {
    let (a, b) = unsafe { (from_raw_parts(a, width), from_raw_parts(b, width)) };
    host_simd::dot_bf16_fast(a, b)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn rms_norm(
    x: *const f32,
    weight: *const f32,
    out: *mut f32,
    rows: usize,
    width: usize,
    eps: f32,
) {
    let x = unsafe { from_raw_parts(x, rows * width) };
    let out = unsafe { from_raw_parts_mut(out, rows * width) };
    let weight = if weight.is_null() {
        None
    } else {
        Some(unsafe { from_raw_parts(weight, width) })
    };
    for (row, dest) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        host_simd::rms_fast(row, weight, dest, eps);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn geglu(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    let gate = unsafe { from_raw_parts(gate, n) };
    let up = unsafe { from_raw_parts(up, n) };
    let out = unsafe { from_raw_parts_mut(out, n) };
    host_simd::geglu_fast(gate, up, out);
}

#[unsafe(no_mangle)]
unsafe extern "C" fn swiglu(up: *mut f32, gate: *const f32, n: usize) {
    let up = unsafe { from_raw_parts_mut(up, n) };
    let gate = unsafe { from_raw_parts(gate, n) };
    host_simd::silu_mul_in_place_fast(up, gate);
}

#[unsafe(no_mangle)]
unsafe extern "C" fn softmax(x: *mut f32, rows: usize, width: usize) {
    let x = unsafe { from_raw_parts_mut(x, rows * width) };
    for row in x.chunks_exact_mut(width) {
        host_simd::softmax_fast_in_place(row);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn quantize_input(x: *const f32, out: *mut i8, n: usize) {
    let x = unsafe { from_raw_parts(x, n) };
    let out = unsafe { from_raw_parts_mut(out, n) };
    for (value, dst) in x.iter().zip(out) {
        *dst = quant::device_input_q(*value) as i8;
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn pack_weight_rows(x: *const i8, out: *mut u8, n: usize, bits: u8) {
    let x = unsafe { from_raw_parts(x, n) };
    let out = unsafe { from_raw_parts_mut(out, n * usize::from(bits) / 8) };
    out.copy_from_slice(&pack::pack_rows(x, bits));
}

#[unsafe(no_mangle)]
unsafe extern "C" fn unpack_weight_rows(x: *const u8, out: *mut i8, n: usize, bits: u8) {
    let x = unsafe { from_raw_parts(x, n) };
    let out = unsafe { from_raw_parts_mut(out, n * 8 / usize::from(bits)) };
    out.copy_from_slice(&pack::unpack_rows(x, bits));
}
