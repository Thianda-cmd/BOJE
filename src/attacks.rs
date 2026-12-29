//! Attack tables. With AVX-512, sliding attacks use PEXT to index and PDEP to expand 16-bit
//! compressed attack sets, which keeps the whole table at 210 KB so that it
//! leaves room in the L2 cache for the network weights.
//!
//! All other builds do without that table: along a line, the difference of two powers of two is
//! just the squares from the nearest man below up to the nearest man above (a publicly known way,
//! "obstruction difference"). The search is as fast with it, within a percent, and it needs no PEXT:
//! AMD's processors before Zen 3 have that instruction, but take many times as long for it.

use crate::types::*;

pub struct Tables {
    pub pawn: [[Bb; 64]; 2],
    pub knight: [Bb; 64],
    pub king: [Bb; 64],
    pub between: [[Bb; 64]; 64],
    pub line: [[Bb; 64]; 64],
    #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
    bishop_mask: [Bb; 64],
    #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
    rook_mask: [Bb; 64],
    bishop_ray: [Bb; 64],
    rook_ray: [Bb; 64],
    #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
    bishop_off: [u32; 64],
    #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
    rook_off: [u32; 64],
    #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
    slider: [u16; 107_648],
    /// The two diagonals through every square, then its file and its rank: the part with smaller
    /// numbers and the part with larger ones, without the square itself.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "bmi2")))]
    arms: [[[Bb; 2]; 4]; 64],
}

static mut TABLES: Tables = unsafe { std::mem::zeroed() };

#[inline(always)]
pub fn t() -> &'static Tables {
    unsafe { &*std::ptr::addr_of!(TABLES) }
}

#[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
#[inline(always)]
fn pext(x: u64, m: u64) -> u64 {
    unsafe { core::arch::x86_64::_pext_u64(x, m) }
}
#[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
#[inline(always)]
fn pdep(x: u64, m: u64) -> u64 {
    unsafe { core::arch::x86_64::_pdep_u64(x, m) }
}

#[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bb) -> Bb {
    let t = t();
    unsafe {
        let i = pext(occ, *t.bishop_mask.get_unchecked(sq)) as usize
            + *t.bishop_off.get_unchecked(sq) as usize;
        pdep(*t.slider.get_unchecked(i) as u64, *t.bishop_ray.get_unchecked(sq))
    }
}

#[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bb) -> Bb {
    let t = t();
    unsafe {
        let i = pext(occ, *t.rook_mask.get_unchecked(sq)) as usize
            + *t.rook_off.get_unchecked(sq) as usize;
        pdep(*t.slider.get_unchecked(i) as u64, *t.rook_ray.get_unchecked(sq))
    }
}

/// What a man sees along a line, whose parts below and above his own square are given: up to and
/// with the nearest man on each side.
#[cfg(not(all(target_feature = "avx512f", target_feature = "bmi2")))]
#[inline(always)]
fn along([below, above]: &[Bb; 2], occ: Bb) -> Bb {
    // All bits from that of the nearest man below on; all there are if there is none.
    let from = (i64::MIN >> (below & occ | 1).leading_zeros()) as Bb;
    let next = above & occ;
    // Twice the nearest man above; 0 if there is none.
    let to = (next & next.wrapping_neg()) << 1;
    (below | above) & from.wrapping_add(to)
}

#[cfg(not(all(target_feature = "avx512f", target_feature = "bmi2")))]
#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bb) -> Bb {
    // SAFETY: squares are below 64.
    let [a, b, _, _] = unsafe { t().arms.get_unchecked(sq) };
    along(a, occ) | along(b, occ)
}

#[cfg(not(all(target_feature = "avx512f", target_feature = "bmi2")))]
#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bb) -> Bb {
    // SAFETY: squares are below 64.
    let [_, _, a, b] = unsafe { t().arms.get_unchecked(sq) };
    along(a, occ) | along(b, occ)
}

/// The men of `who` that a bishop on `sq` would attack. Works the attacks out only if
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

fn slow_slide(sq: usize, occ: Bb, dirs: &[(i32, i32)], drop_edge: bool) -> Bb {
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
        #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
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
        #[cfg(not(all(target_feature = "avx512f", target_feature = "bmi2")))]
        for s in 0..64 {
            tb.arms[s] = [(1, 1), (1, -1), (0, 1), (1, 0)].map(|(f, r)| {
                let line = slow_slide(s, 0, &[(f, r), (-f, -r)], false);
                [line & (bit(s) - 1), line & !(bit(s) - 1)]
            });
            tb.bishop_ray[s] = slow_slide(s, 0, &DIAG, false);
            tb.rook_ray[s] = slow_slide(s, 0, &ORTH, false);
        }
        #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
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
        #[cfg(all(target_feature = "avx512f", target_feature = "bmi2"))]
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Attacks of bishops and rooks are those found square by square, for boards from empty to full.
    #[test]
    fn sliding_attacks_match() {
        init();
        let mut rng = Rng(21);
        for i in 0..200_000 {
            // From 1 to 8 numbers one after the other: ever fewer men, or ever more.
            let few = (0..i % 8).fold(rng.next(), |x, _| x & rng.next());
            let occ = if i % 16 < 8 { few } else { !few };
            let (s, who) = (rng.below(64), rng.next());
            let (b, r) = (slow_slide(s, occ, &DIAG, false), slow_slide(s, occ, &ORTH, false));
            assert_eq!((bishop_attacks(s, occ), rook_attacks(s, occ)), (b, r), "{s} {occ:x}");
            assert_eq!((bishop_hits(s, occ, who), rook_hits(s, occ, who)), (b & who, r & who), "{s} {occ:x}");
        }
    }
}
