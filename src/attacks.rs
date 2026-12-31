//! What men attack. With AVX-512 all that a square can see stands on one card: the eight rays from it and the squares
//! from which pawns, knights and kings reach it, two lines of memory side by side. Bishops and rooks look along their rays there.
//! Until version 19 they had a table of 210 KB (PEXT and PDEP). It took fewer instructions, but nobody else read it, so it did
//! not stay in the second cache beside the network's weights: on a busy computer the search waited for it 3 to 4% of its time.
//!
//! All other builds find a slider's squares along a line by the difference of two powers of two: those from the nearest man below up
//! to the nearest man above (a publicly known way, "obstruction difference").

use crate::types::*;

pub struct Tables {
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    pawn: [[Bb; 64]; 2],
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    knight: [Bb; 64],
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    king: [Bb; 64],
    pub between: [[Bb; 64]; 64],
    pub line: [[Bb; 64]; 64],
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    bishop_ray: [Bb; 64],
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    rook_ray: [Bb; 64],
    /// The two diagonals through every square, then its file and its rank: the part with smaller
    /// numbers and the part with larger ones, without the square itself.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    arms: [[[Bb; 2]; 4]; 64],
}

static mut TABLES: Tables = unsafe { std::mem::zeroed() };

#[inline(always)]
pub fn t() -> &'static Tables {
    unsafe { &*std::ptr::addr_of!(TABLES) }
}

/// All that a square can see. Nothing here depends on where the men stand.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub struct Card {
    /// The squares in the eight directions, without the square itself: file and rank upwards, the diagonals to the right and to
    /// the left upwards (+8, +1, +9, +7), then the same lines the other way.
    pub ray: [Bb; 8],
    /// From where a white pawn, a black pawn, a knight, a king attacks this square.
    pub by: [Bb; 4],
    /// File and rank, both diagonals: the rays above taken together.
    pub orth: Bb,
    pub diag: Bb,
}

#[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
static CARD: [Card; 64] = {
    /// The squares that lie `steps` away, or all in that direction.
    const fn towards(s: usize, (df, dr): (i32, i32), all: bool) -> Bb {
        let (mut f, mut r, mut b) = ((s & 7) as i32 + df, (s >> 3) as i32 + dr, 0);
        while f >= 0 && f < 8 && r >= 0 && r < 8 {
            b |= bit((r * 8 + f) as usize);
            if !all {
                break;
            }
            f += df;
            r += dr;
        }
        b
    }
    const fn near(s: usize, steps: &[(i32, i32)]) -> Bb {
        let (mut i, mut b) = (0, 0);
        while i < steps.len() {
            b |= towards(s, steps[i], false);
            i += 1;
        }
        b
    }
    const RAYS: [(i32, i32); 8] = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1)];
    let mut t = [Card { ray: [0; 8], by: [0; 4], orth: 0, diag: 0 }; 64];
    let mut s = 0;
    while s < 64 {
        let mut d = 0;
        while d < 8 {
            t[s].ray[d] = towards(s, RAYS[d], true);
            d += 1;
        }
        let r = &t[s].ray;
        (t[s].orth, t[s].diag) = (r[0] | r[1] | r[4] | r[5], r[2] | r[3] | r[6] | r[7]);
        let leaps = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)];
        t[s].by = [near(s, &[(-1, -1), (1, -1)]), near(s, &[(-1, 1), (1, 1)]), near(s, &leaps), near(s, &RAYS)];
        s += 1;
    }
    t
};

#[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
#[inline(always)]
pub fn card(sq: usize) -> &'static Card {
    // SAFETY: squares are below 64.
    unsafe { CARD.get_unchecked(sq) }
}

impl Tables {
    /// Squares that a pawn of colour c attacks from sq.
    #[inline(always)]
    pub fn pawn(&self, c: usize, sq: usize) -> Bb {
        // (They are those from which a pawn of the other colour attacks sq.)
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
        return card(sq).by[c ^ 1];
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
        self.pawn[c][sq]
    }
    #[inline(always)]
    pub fn knight(&self, sq: usize) -> Bb {
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
        return card(sq).by[2];
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
        self.knight[sq]
    }
    #[inline(always)]
    pub fn king(&self, sq: usize) -> Bb {
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
        return card(sq).by[3];
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
        self.king[sq]
    }
}

/// What a man on sq sees along two lines, up to and with the nearest man on each side: file and rank (FROM = 0) or both
/// diagonals (FROM = 2). (Rays, and the nearest man as the lowest or the highest bit on them: an old public way, from the AI's memory.)
#[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
#[inline(always)]
fn along<const FROM: usize>(sq: usize, occ: Bb) -> Bb {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512 is there, and FROM + 4 + 2 <= 8.
    unsafe {
        let ray = card(sq).ray.as_ptr();
        let (up, down) = (_mm_load_si128(ray.add(FROM) as *const _), _mm_load_si128(ray.add(FROM + 4) as *const _));
        let occ = _mm_set1_epi64x(occ as i64);
        // Upwards: all bits up to that of the nearest man. Downwards: all from his on. If there is none: all.
        let (a, b) = (_mm_and_si128(occ, up), _mm_and_si128(occ, down));
        let a = _mm_xor_si128(a, _mm_add_epi64(a, _mm_set1_epi64x(-1)));
        let b = _mm_srav_epi64(_mm_set1_epi64x(i64::MIN), _mm_lzcnt_epi64(b));
        let both = _mm_or_si128(_mm_and_si128(a, up), _mm_and_si128(b, down));
        _mm_cvtsi128_si64(_mm_or_si128(both, _mm_unpackhi_epi64(both, both))) as Bb
    }
}

#[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bb) -> Bb {
    along::<2>(sq, occ)
}

#[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bb) -> Bb {
    along::<0>(sq, occ)
}

/// The squares of both diagonals through sq, of its file and rank.
#[inline(always)]
fn diagonals(sq: usize) -> Bb {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
    return card(sq).diag;
    // SAFETY: squares are below 64.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    unsafe {
        *t().bishop_ray.get_unchecked(sq)
    }
}
#[inline(always)]
fn file_and_rank(sq: usize) -> Bb {
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
    return card(sq).orth;
    // SAFETY: as above.
    #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
    unsafe {
        *t().rook_ray.get_unchecked(sq)
    }
}

/// What a man sees along a line, whose parts below and above his own square are given: up to and
/// with the nearest man on each side.
#[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
#[inline(always)]
fn along([below, above]: &[Bb; 2], occ: Bb) -> Bb {
    // All bits from that of the nearest man below on; all there are if there is none.
    let from = (i64::MIN >> (below & occ | 1).leading_zeros()) as Bb;
    let next = above & occ;
    // Twice the nearest man above; 0 if there is none.
    let to = (next & next.wrapping_neg()) << 1;
    (below | above) & from.wrapping_add(to)
}

#[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bb) -> Bb {
    // SAFETY: squares are below 64.
    let [a, b, _, _] = unsafe { t().arms.get_unchecked(sq) };
    along(a, occ) | along(b, occ)
}

#[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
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
    if diagonals(sq) & who == 0 {
        0
    } else {
        bishop_attacks(sq, occ) & who
    }
}

/// The same for a rook.
#[inline(always)]
pub fn rook_hits(sq: usize, occ: Bb, who: Bb) -> Bb {
    if file_and_rank(sq) & who == 0 {
        0
    } else {
        rook_attacks(sq, occ) & who
    }
}

/// Attacks of any piece except pawns.
#[inline(always)]
pub fn piece_attacks(pt: usize, sq: usize, occ: Bb) -> Bb {
    match pt {
        KNIGHT => t().knight(sq),
        BISHOP => bishop_attacks(sq, occ),
        ROOK => rook_attacks(sq, occ),
        QUEEN => bishop_attacks(sq, occ) | rook_attacks(sq, occ),
        _ => t().king(sq),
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

#[cfg(any(test, not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))))]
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

#[cfg(any(test, not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))))]
const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
#[cfg(any(test, not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))))]
const ORTH: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Must run once before anything else in the engine.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let tb = unsafe { &mut *std::ptr::addr_of_mut!(TABLES) };
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
        {
            let step = |sq: usize, df: i32, dr: i32| -> Bb {
                let (f, r) = ((sq & 7) as i32 + df, (sq >> 3) as i32 + dr);
                if (0..8).contains(&f) && (0..8).contains(&r) {
                    bit((r * 8 + f) as usize)
                } else {
                    0
                }
            };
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
        }
        #[cfg(not(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl")))]
        for s in 0..64 {
            tb.arms[s] = [(1, 1), (1, -1), (0, 1), (1, 0)].map(|(f, r)| {
                let line = slow_slide(s, 0, &[(f, r), (-f, -r)], false);
                [line & (bit(s) - 1), line & !(bit(s) - 1)]
            });
            tb.bishop_ray[s] = slow_slide(s, 0, &DIAG, false);
            tb.rook_ray[s] = slow_slide(s, 0, &ORTH, false);
        }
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

    /// Pawns, knights and kings, step by step.
    #[test]
    fn near_attacks_match() {
        init();
        for s in 0..64 {
            let near = |steps: &[(i32, i32)]| {
                steps.iter().fold(0, |b, (df, dr)| {
                    let (f, r) = ((s & 7) as i32 + df, (s >> 3) as i32 + dr);
                    b | if (0..8).contains(&f) && (0..8).contains(&r) { bit((r * 8 + f) as usize) } else { 0 }
                })
            };
            let leaps = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)];
            assert_eq!((t().pawn(WHITE, s), t().pawn(BLACK, s)), (near(&[(-1, 1), (1, 1)]), near(&[(-1, -1), (1, -1)])), "{s}");
            assert_eq!((t().knight(s), t().king(s)), (near(&leaps), near(&[DIAG, ORTH].concat())), "{s}");
        }
    }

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
