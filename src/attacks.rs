//! Attack tables. Sliding attacks use PEXT to index and PDEP to expand 16-bit
//! compressed attack sets, which keeps the whole table at 210 KB so that it
//! leaves room in the L2 cache for the network weights.

use crate::types::*;

pub struct Tables {
    pub pawn: [[Bb; 64]; 2],
    pub knight: [Bb; 64],
    pub king: [Bb; 64],
    pub between: [[Bb; 64]; 64],
    pub line: [[Bb; 64]; 64],
    bishop_mask: [Bb; 64],
    rook_mask: [Bb; 64],
    bishop_ray: [Bb; 64],
    rook_ray: [Bb; 64],
    bishop_off: [u32; 64],
    rook_off: [u32; 64],
    slider: [u16; 107_648],
}

static mut TABLES: Tables = unsafe { std::mem::zeroed() };

#[inline(always)]
pub fn t() -> &'static Tables {
    unsafe { &*std::ptr::addr_of!(TABLES) }
}

#[cfg(target_feature = "bmi2")]
#[inline(always)]
fn pext(x: u64, m: u64) -> u64 {
    unsafe { core::arch::x86_64::_pext_u64(x, m) }
}
#[cfg(target_feature = "bmi2")]
#[inline(always)]
fn pdep(x: u64, m: u64) -> u64 {
    unsafe { core::arch::x86_64::_pdep_u64(x, m) }
}
#[cfg(not(target_feature = "bmi2"))]
#[inline]
fn pext(x: u64, mut m: u64) -> u64 {
    let (mut r, mut i) = (0, 0);
    while m != 0 {
        let b = m & m.wrapping_neg();
        if x & b != 0 {
            r |= 1 << i;
        }
        i += 1;
        m ^= b;
    }
    r
}
#[cfg(not(target_feature = "bmi2"))]
#[inline]
fn pdep(x: u64, mut m: u64) -> u64 {
    let (mut r, mut i) = (0, 0);
    while m != 0 {
        let b = m & m.wrapping_neg();
        if x >> i & 1 != 0 {
            r |= b;
        }
        i += 1;
        m ^= b;
    }
    r
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bb) -> Bb {
    let t = t();
    unsafe {
        let i = pext(occ, *t.bishop_mask.get_unchecked(sq)) as usize
            + *t.bishop_off.get_unchecked(sq) as usize;
        pdep(*t.slider.get_unchecked(i) as u64, *t.bishop_ray.get_unchecked(sq))
    }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bb) -> Bb {
    let t = t();
    unsafe {
        let i = pext(occ, *t.rook_mask.get_unchecked(sq)) as usize
            + *t.rook_off.get_unchecked(sq) as usize;
        pdep(*t.slider.get_unchecked(i) as u64, *t.rook_ray.get_unchecked(sq))
    }
}

/// The men of `who` that a bishop on `sq` would attack. Looks into the big table only if
/// one of them stands on a diagonal through `sq` at all: for the square of a king and
/// the enemy's bishops and queens that is the exception.
#[inline(always)]
pub fn bishop_hits(sq: usize, occ: Bb, who: Bb) -> Bb {
    // SAFETY: as in `bishop_attacks`, sq < 64.
    if unsafe { *t().bishop_ray.get_unchecked(sq) } & who == 0 {
        0
    } else {
        bishop_attacks(sq, occ) & who
    }
}

/// The same for a rook.
#[inline(always)]
pub fn rook_hits(sq: usize, occ: Bb, who: Bb) -> Bb {
    // SAFETY: as in `rook_attacks`, sq < 64.
    if unsafe { *t().rook_ray.get_unchecked(sq) } & who == 0 {
        0
    } else {
        rook_attacks(sq, occ) & who
    }
}

/// Attacks of any piece except pawns.
#[inline(always)]
pub fn piece_attacks(pt: usize, sq: usize, occ: Bb) -> Bb {
    match pt {
        KNIGHT => t().knight[sq],
        BISHOP => bishop_attacks(sq, occ),
        ROOK => rook_attacks(sq, occ),
        QUEEN => bishop_attacks(sq, occ) | rook_attacks(sq, occ),
        _ => t().king[sq],
    }
}

/// All squares attacked by a set of pawns.
#[inline(always)]
pub fn pawn_set_attacks(color: usize, pawns: Bb) -> Bb {
    if color == WHITE {
        (pawns & !FILE_A) << 7 | (pawns & !FILE_H) << 9
    } else {
        (pawns & !FILE_A) >> 9 | (pawns & !FILE_H) >> 7
    }
}

fn slow_slide(sq: usize, occ: Bb, dirs: &[(i32, i32); 4], drop_edge: bool) -> Bb {
    let mut r = 0;
    for &(df, dr) in dirs {
        let (mut f, mut k) = ((sq & 7) as i32, (sq >> 3) as i32);
        loop {
            f += df;
            k += dr;
            if !(0..8).contains(&f) || !(0..8).contains(&k) {
                break;
            }
            if drop_edge && (!(0..8).contains(&(f + df)) || !(0..8).contains(&(k + dr))) {
                break;
            }
            let b = bit((k * 8 + f) as usize);
            r |= b;
            if occ & b != 0 {
                break;
            }
        }
    }
    r
}

const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ORTH: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Must run once before anything else in the engine.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let tb = unsafe { &mut *std::ptr::addr_of_mut!(TABLES) };
        let step = |sq: usize, df: i32, dr: i32| -> Bb {
            let (f, r) = ((sq & 7) as i32 + df, (sq >> 3) as i32 + dr);
            if (0..8).contains(&f) && (0..8).contains(&r) {
                bit((r * 8 + f) as usize)
            } else {
                0
            }
        };
        let mut off = 0usize;
        for s in 0..64 {
            tb.pawn[WHITE][s] = step(s, -1, 1) | step(s, 1, 1);
            tb.pawn[BLACK][s] = step(s, -1, -1) | step(s, 1, -1);
            for (a, b) in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)] {
                tb.knight[s] |= step(s, a, b);
            }
            for (a, b) in DIAG.iter().chain(ORTH.iter()) {
                tb.king[s] |= step(s, *a, *b);
            }
        }
        for (rook, dirs) in [(false, &DIAG), (true, &ORTH)] {
            for s in 0..64 {
                let mask = slow_slide(s, 0, dirs, true);
                let ray = slow_slide(s, 0, dirs, false);
                if rook {
                    tb.rook_mask[s] = mask;
                    tb.rook_ray[s] = ray;
                    tb.rook_off[s] = off as u32;
                } else {
                    tb.bishop_mask[s] = mask;
                    tb.bishop_ray[s] = ray;
                    tb.bishop_off[s] = off as u32;
                }
                let mut sub = 0u64;
                loop {
                    let att = slow_slide(s, sub, dirs, false);
                    tb.slider[off + pext(sub, mask) as usize] = pext(att, ray) as u16;
                    sub = sub.wrapping_sub(mask) & mask;
                    if sub == 0 {
                        break;
                    }
                }
                off += 1 << mask.count_ones();
            }
        }
        assert_eq!(off, 107_648);
        for a in 0..64 {
            for b in 0..64 {
                if a == b {
                    continue;
                }
                let (ba, bb) = (bit(a), bit(b));
                if bishop_attacks(a, 0) & bb != 0 {
                    tb.line[a][b] = (bishop_attacks(a, 0) & bishop_attacks(b, 0)) | ba | bb;
                    tb.between[a][b] = bishop_attacks(a, bb) & bishop_attacks(b, ba);
                } else if rook_attacks(a, 0) & bb != 0 {
                    tb.line[a][b] = (rook_attacks(a, 0) & rook_attacks(b, 0)) | ba | bb;
                    tb.between[a][b] = rook_attacks(a, bb) & rook_attacks(b, ba);
                }
            }
        }
    });
}
