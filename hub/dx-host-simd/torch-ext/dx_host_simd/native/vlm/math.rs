// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Copied by sync.py.

#[allow(clippy::excessive_precision)]

const GELU_SCALE: f32 = 0.797_884_560_802_865_4;

pub fn gelu_tanh(x: f32) -> f32 {
    let inner = ((0.044_715f32 * x) * x).mul_add(x, x);
    (0.5 * x) * (1.0 + (GELU_SCALE * inner).tanh())
}
