// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Copied by sync.py.

pub const LANES: usize = 64;

pub fn pack_rows(rows: &[i8], bits: u8) -> Vec<u8> {
    assert!(matches!(bits, 2 | 4 | 6) && rows.len().is_multiple_of(LANES), "pack_rows: {} values at {bits} bits", rows.len());
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(rows.len() * bits as usize / 8);
    let (mut acc, mut have) = (0u32, 0u32);
    for &v in rows {
        acc |= (v as u8 as u32 & mask) << have;
        have += u32::from(bits);
        while have >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            have -= 8;
        }
    }
    out
}

pub fn unpack_rows(packed: &[u8], bits: u8) -> Vec<i8> {
    assert!(matches!(bits, 2 | 4 | 6), "unpack_rows: {bits} bits");
    let (mask, sign) = ((1u32 << bits) - 1, 1u32 << (bits - 1));
    let mut out = Vec::with_capacity(packed.len() * 8 / bits as usize);
    let (mut acc, mut have) = (0u32, 0u32);
    for &b in packed {
        acc |= u32::from(b) << have;
        have += 8;
        while have >= u32::from(bits) {
            let u = acc & mask;
            out.push(if u & sign != 0 { (u as i32 - (1 << bits)) as i8 } else { u as i8 });
            acc >>= bits;
            have -= u32::from(bits);
        }
    }
    out
}
