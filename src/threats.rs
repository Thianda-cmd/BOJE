//! Which men are attacked, by what, and whether they are defended.

use crate::attacks::*;
use crate::position::Position;
use crate::types::*;

/// Squares attacked by one side: `by[0]` by pawns, `by[1]` by pawns or minor
/// pieces, `by[2]` also by rooks, `by[3]` by any man.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Attacked {
    pub by: [Bb; 4],
}

/// For both colours. Sliders stop at every man, kings included; that differs
/// from `node_info` only when a king is in check.
#[cfg(target_feature = "avx512f")]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub fn attacked(p: &Position) -> [Attacked; 2] {
    use core::arch::x86_64::*;
    const A: i64 = FILE_A as i64;
    const H: i64 = FILE_H as i64;
    const R1: i64 = 0xFF;
    const R8: i64 = (0xFFu64 << 56) as i64;
    let tb = t();
    let empty = !p.occ();
    // One register holds eight directions: four lines, then four diagonals. All
    // rays are filled at once by doubling the distance three times. The moves are
    // rotations, so `keep` also clears what wrapped around the ranks.
    unsafe {
        let one = _mm512_setr_epi64(8, 56, 1, 63, 9, 55, 7, 57);
        let two = _mm512_add_epi64(one, one);
        let four = _mm512_add_epi64(two, two);
        let keep = _mm512_setr_epi64(!R1, !R8, !A, !H, !(A | R1), !(H | R8), !(H | R1), !(A | R8));
        let way = _mm512_and_si512(_mm512_set1_epi64(empty as i64), keep);
        let way2 = _mm512_and_si512(way, _mm512_rolv_epi64(way, one));
        let way4 = _mm512_and_si512(way2, _mm512_rolv_epi64(way2, two));
        // from | way & moved
        let grow = |from: __m512i, way: __m512i, by: __m512i| _mm512_ternarylogic_epi64::<0xF8>(from, way, _mm512_rolv_epi64(from, by));
        let fill = |from: __m512i| {
            let x = grow(grow(grow(from, way, one), way2, two), way4, four);
            _mm512_and_si512(_mm512_rolv_epi64(x, one), keep)
        };
        // Everything the lower four lanes reach, and the upper four.
        let gather = |x: __m512i| -> (Bb, Bb) {
            let (l, d) = (_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x));
            let y = _mm256_or_si256(_mm256_unpacklo_epi64(l, d), _mm256_unpackhi_epi64(l, d));
            let y = _mm_or_si128(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y));
            (_mm_cvtsi128_si64(y) as Bb, _mm_extract_epi64::<1>(y) as Bb)
        };
        [0, 1].map(|c| {
            let own = p.colors[c];
            let men = |pt: usize| own & p.types[pt];
            let slow = _mm512_mask_set1_epi64(_mm512_set1_epi64(men(ROOK) as i64), 0xF0, men(BISHOP) as i64);
            let (lines, diagonals) = gather(fill(slow));
            let queens = men(QUEEN);
            let by_queen = if queens != 0 {
                let (x, y) = gather(fill(_mm512_set1_epi64(queens as i64)));
                x | y
            } else {
                0
            };
            let pawns = pawn_set_attacks(c, men(PAWN));
            let minor = pawns | knight_set_attacks(men(KNIGHT)) | diagonals;
            let rook = minor | lines;
            Attacked { by: [pawns, minor, rook, rook | by_queen | tb.king[p.king_sq(c)]] }
        })
    }
}

#[cfg(all(not(target_feature = "avx512f"), target_feature = "bmi2"))]
#[inline(always)]
pub fn attacked(p: &Position) -> [Attacked; 2] {
    attacked_plain(p)
}

/// Without PEXT the tables are slow, and filling the rays with shifts is faster.
#[cfg(not(any(target_feature = "avx512f", target_feature = "bmi2")))]
#[inline(always)]
pub fn attacked(p: &Position) -> [Attacked; 2] {
    attacked_fill(p)
}

/// The same as the AVX-512 version, one direction after the other.
pub fn attacked_fill(p: &Position) -> [Attacked; 2] {
    let tb = t();
    let empty = !p.occ();
    // Moves by `by` squares up (left shift) and down, for each kind of line.
    let ray = |from: Bb, by: u32, left: bool, keep: Bb| -> Bb {
        let go = |x: Bb, n: u32| if left { x << n } else { x >> n };
        let way = empty & keep;
        let from = from | way & go(from, by);
        let way = way & go(way, by);
        let from = from | way & go(from, 2 * by);
        let way = way & go(way, 2 * by);
        let from = from | way & go(from, 4 * by);
        go(from, by) & keep
    };
    let lines = |s: Bb| ray(s, 8, true, !0) | ray(s, 8, false, !0) | ray(s, 1, true, !FILE_A) | ray(s, 1, false, !FILE_H);
    let diagonals = |s: Bb| ray(s, 9, true, !FILE_A) | ray(s, 7, true, !FILE_H) | ray(s, 7, false, !FILE_A) | ray(s, 9, false, !FILE_H);
    [0, 1].map(|c| {
        let own = p.colors[c];
        let pawns = pawn_set_attacks(c, own & p.types[PAWN]);
        let (bishops, rooks, queens) = (own & p.types[BISHOP], own & p.types[ROOK], own & p.types[QUEEN]);
        let mut minor = pawns | knight_set_attacks(own & p.types[KNIGHT]);
        if bishops != 0 {
            minor |= diagonals(bishops);
        }
        let rook = minor | if rooks != 0 { lines(rooks) } else { 0 };
        let queen = if queens != 0 { lines(queens) | diagonals(queens) } else { 0 };
        Attacked { by: [pawns, minor, rook, rook | queen | tb.king[p.king_sq(c)]] }
    })
}

/// The same with table lookups, piece by piece.
pub fn attacked_plain(p: &Position) -> [Attacked; 2] {
    let tb = t();
    let occ = p.occ();
    [0, 1].map(|c| {
        let own = p.colors[c];
        let pawns = pawn_set_attacks(c, own & p.types[PAWN]);
        let mut minor = pawns | knight_set_attacks(own & p.types[KNIGHT]);
        let mut b = own & p.types[BISHOP];
        while b != 0 {
            minor |= bishop_attacks(pop(&mut b), occ);
        }
        let mut rook = minor;
        let mut b = own & p.types[ROOK];
        while b != 0 {
            rook |= rook_attacks(pop(&mut b), occ);
        }
        let mut all = rook | tb.king[p.king_sq(c)];
        let mut b = own & p.types[QUEEN];
        while b != 0 {
            let s = pop(&mut b);
            all |= bishop_attacks(s, occ) | rook_attacks(s, occ);
        }
        Attacked { by: [pawns, minor, rook, all] }
    })
}

/// All squares attacked by a set of knights.
#[inline(always)]
pub fn knight_set_attacks(s: Bb) -> Bb {
    let (l1, r1) = (s >> 1 & !FILE_H, s << 1 & !FILE_A);
    let (l2, r2) = (s >> 2 & !(FILE_H | FILE_H >> 1), s << 2 & !(FILE_A | FILE_A << 1));
    let (near, far) = (l1 | r1, l2 | r2);
    near << 16 | near >> 16 | far << 8 | far >> 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_match_tables() {
        crate::attacks::init();
        let mut rng = Rng(5);
        let mut seen = 0;
        for f in crate::bench::FENS {
            for _ in 0..200 {
                let mut p = Position::from_fen(f).unwrap();
                for _ in 0..60 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    p.make(l.as_slice()[rng.below(l.n)]);
                    let a = attacked(&p);
                    assert_eq!(a, attacked_plain(&p), "{}", p.fen());
                    assert_eq!(a, attacked_fill(&p), "{}", p.fen());
                    if p.checkers == 0 {
                        let (n, them) = (p.node_info(), p.stm as usize ^ 1);
                        assert_eq!([n.by_pawn, n.by_minor, n.by_rook, n.threats], a[them].by, "{}", p.fen());
                    }
                    seen += 1;
                }
            }
        }
        assert!(seen > 50_000);
    }
}
