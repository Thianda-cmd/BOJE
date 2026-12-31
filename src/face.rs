//! Contacts with AVX-512: which go and come, from pictures "by square". A position is two bytes a square: twelve bits say which kinds
//! of men look at the man there, in the order of `facts::Sets`, four bits which man it is. The pictures of all plies stand
//! side by side, so that the one most like a new position is found among eight at once. Also the pawn pairs, which true pairs have too.

use crate::facts;
use crate::folded::{way, Table};
use crate::kept::{same_way, Change, Pawns, Rows, EDGES};
use crate::position::Position;
use crate::types::*;
use crate::wide::Sets;
use core::arch::x86_64::*;

/// A row's number: 16 bits for contacts (11,520 rows with the pawn pairs), 32 for true pairs.
pub trait Number: Copy {
    fn of(x: u32) -> Self;
    fn at(self) -> usize;
}
impl Number for u16 {
    #[inline(always)]
    fn of(x: u32) -> u16 {
        x as u16
    }
    #[inline(always)]
    fn at(self) -> usize {
        self as usize
    }
}
impl Number for u32 {
    #[inline(always)]
    fn of(x: u32) -> u32 {
        x
    }
    #[inline(always)]
    fn at(self) -> usize {
        self as usize
    }
}

const fn turn_table() -> [u8; 64] {
    // For rank r the bytes of the eight sets, the last one first: what the product of bit matrices wants.
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = ((7 - i % 8) * 8 + i / 8) as u8;
        i += 1;
    }
    t
}
static TURN: Table<[u8; 64]> = Table(turn_table());
const fn ident() -> [u8; 64] {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = i as u8;
        i += 1;
    }
    t
}
static SQUARE: Table<[u8; 64]> = Table(ident());
/// For bit p of eight bytes: number of the byte (upper half) and of the set (lower half); once for `low`, once for `high`.
const fn spot_table(plus: u8) -> [u8; 64] {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (i as u8 / 8) << 4 | (i as u8 % 8 + plus);
        i += 1;
    }
    t
}
static SPOT: Table<[[u8; 64]; 2]> = Table([spot_table(0), spot_table(8)]);
/// Kinds of the sets.
const KINDS: [usize; 6] = [ROOK, QUEEN, BISHOP, KNIGHT, PAWN, KING];
/// Offset of the looker for the view of each side, twice sixteen numbers.
const fn lookers(v: usize) -> [u16; 32] {
    let mut t = [0; 32];
    let mut i = 0;
    while i < 32 {
        if i % 16 < 12 {
            t[i] = ((i % 2 ^ v) * 6 + KINDS[i % 16 / 2]) as u16;
        }
        i += 1;
    }
    t
}
static LOOKER: Table<[[u16; 32]; 2]> = Table([lookers(0), lookers(1)]);
/// First row of the man with this piece code, for the view of each side (16 numbers each).
const fn men() -> [u16; 32] {
    let mut t = [0; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = (((i % 16 / 8 ^ i / 16) * 6 + i % 8) * 64 * 12) as u16;
        i += 1;
    }
    t
}
static MAN: Table<[u16; 32]> = Table(men());

#[inline(always)]
unsafe fn load<T>(x: *const T) -> __m512i {
    _mm512_loadu_si512(x as *const _)
}

/// Eight sets of squares, one in each lane, as a byte for each square: bit i for lane i.
#[inline(always)]
pub unsafe fn by_square(x: __m512i) -> __m512i {
    _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64), _mm512_permutexvar_epi8(load(TURN.0.as_ptr()), x))
}
#[inline(always)]
pub unsafe fn squares() -> __m512i {
    load(SQUARE.0.as_ptr())
}
/// For bit p of eight bytes: number of the byte << 4 | number of the bit (i = 0), and 8 more (i = 1).
#[inline(always)]
pub unsafe fn spots(i: usize) -> __m512i {
    load(SPOT.0[i].as_ptr())
}

/// The picture of a position: rooks, queens, bishops and knights that look at the man on each square, White's and Black's in turns;
/// then pawns and kings in the lower half of a byte, the man himself (piece code) in the upper one. `hits`: the squares that each of
/// the twelve kinds of men attacks.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub unsafe fn face(p: &Position, hits: &facts::Sets) -> [__m512i; 2] {
    let occ = p.occ();
    let turn = load(TURN.0.as_ptr());
    let unit = _mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64);
    let a = _mm512_permutexvar_epi8(turn, load(hits.as_ptr()));
    let b = _mm512_permutexvar_epi8(turn, _mm512_zextsi256_si512(_mm256_loadu_si256(hits.as_ptr().add(8) as *const _)));
    let low = _mm512_maskz_gf2p8affine_epi64_epi8::<0>(occ, unit, a);
    let high = _mm512_maskz_gf2p8affine_epi64_epi8::<0>(occ, unit, b);
    [low, _mm512_or_si512(high, _mm512_slli_epi16::<4>(load(p.board.as_ptr())))]
}

/// Which of eight neighbouring plies is most like the new position: the bits of the lookers that differ, and four for each pawn that is not the same (a
/// pawn has about four pairs). None if the best one was seen another way round.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub unsafe fn nearest(new: [__m512i; 2], pawns: Pawns, faces: *const Sets, others: *const Pawns) -> Option<usize> {
    let bits = _mm512_set1_epi8(15);
    let part = |i: usize| {
        let old = (*faces.add(i)).get();
        let x = _mm512_xor_si512(new[0], old[0]);
        let y = _mm512_ternarylogic_epi64::<0x28>(new[1], old[1], bits); // what differs, without the men
        _mm512_add_epi64(_mm512_popcnt_epi64(x), _mm512_popcnt_epi64(y))
    };
    least(part, pawns, others)
}

/// The nearest of eight: `part` counts what differs in eight lanes, four are added for each pawn that is not the same.
#[inline(always)]
pub unsafe fn least(part: impl Fn(usize) -> __m512i, pawns: Pawns, others: *const Pawns) -> Option<usize> {
    // Four counts in the four words of each lane.
    let four = |i: usize, j: usize, k: usize, l: usize| {
        let a = _mm512_or_si512(part(i), _mm512_slli_epi64::<16>(part(j)));
        _mm512_ternarylogic_epi64::<0xFE>(a, _mm512_slli_epi64::<32>(part(k)), _mm512_slli_epi64::<48>(part(l)))
    };
    let across = |a, b| _mm512_add_epi16(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    let x = across(four(0, 4, 1, 5), four(2, 6, 3, 7));
    let x = _mm256_add_epi16(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x));
    let x = _mm_add_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
    let mine = _mm512_broadcast_i64x2(_mm_set_epi64x(pawns[1] as i64, pawns[0] as i64));
    let of = |i: usize| _mm512_popcnt_epi64(_mm512_xor_si512(mine, load(others.add(i))));
    let y = _mm512_cvtepi64_epi16(_mm512_slli_epi64::<2>(across(of(0), of(4))));
    let k = _mm_cvtsi128_si32(_mm_minpos_epu16(_mm_add_epi16(x, y))) as u32 >> 16;
    let k = (0x7362_5140u32 >> (4 * k) & 7) as usize;
    same_way(&*others.add(k), &pawns).then_some(k)
}

/// One list: `low` and `high` have the relations that go or come and, in the upper half of `high`, the men. Behind the list stand empty rows for at least
/// 32 places from the last portion's beginning. False (then nothing useful is written) if eight squares have more than 32 rows.
#[inline(always)]
unsafe fn list(low: __m512i, high: __m512i, first: u16, empty: u16, flip: __m512i, out: &mut Rows<u16>) -> bool {
    let bits = _mm512_set1_epi8(15);
    let some = _mm512_test_epi8_mask(low, low) | _mm512_test_epi8_mask(high, bits);
    let mut a = _mm512_maskz_compress_epi8(some, low);
    let mut b = _mm512_maskz_compress_epi8(some, high);
    let mut s = _mm512_maskz_compress_epi8(some, load(SQUARE.0.as_ptr()));
    let mut left = some.count_ones() as i32;
    let none = _mm512_set1_epi16(empty as i16);
    let view = _mm512_inserti64x4::<1>(_mm512_setzero_si512(), _mm256_set1_epi16(16));
    out.n = 0;
    loop {
        // Eight squares. The numbers of all bits in one row, those of `high` behind those of `low`.
        let x = _mm_cvtsi128_si64(_mm512_castsi512_si128(a)) as u64;
        let y = _mm_cvtsi128_si64(_mm512_castsi512_si128(b)) as u64 & 0x0F0F_0F0F_0F0F_0F0F;
        let (n, m) = (x.count_ones(), y.count_ones());
        if n + m > 32 {
            return false;
        }
        let e = _mm512_maskz_compress_epi8(x, load(SPOT.0[0].as_ptr()));
        let e = _mm512_mask_expand_epi8(e, !0u64 << n, _mm512_maskz_compress_epi8(y, load(SPOT.0[1].as_ptr())));
        let e = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(e));
        // First row of each of the squares, for both views: eight numbers from place 0 on, eight from place 16 on.
        let man = _mm512_broadcast_i32x4(_mm_srli_epi16::<4>(_mm_cvtepu8_epi16(_mm512_castsi512_si128(b))));
        let square = _mm512_broadcast_i32x4(_mm_cvtepu8_epi16(_mm512_castsi512_si128(s)));
        let man = _mm512_permutexvar_epi16(_mm512_or_si512(man, view), load(MAN.0.as_ptr()));
        let square = _mm512_mullo_epi16(_mm512_xor_si512(square, flip), _mm512_set1_epi16(12));
        let base = _mm512_add_epi16(_mm512_add_epi16(man, square), _mm512_set1_epi16(first as i16));
        let at = _mm512_srli_epi16::<4>(e);
        let here = _bzhi_u32(!0, n + m);
        for v in 0..2 {
            let at = if v == 0 { at } else { _mm512_or_si512(at, _mm512_set1_epi16(16)) };
            let row = _mm512_mask_add_epi16(none, here, _mm512_permutexvar_epi16(at, base), _mm512_permutexvar_epi16(e, load(LOOKER.0[v].as_ptr())));
            _mm512_storeu_si512(out.row[v].as_mut_ptr().add(out.n) as *mut _, row);
        }
        out.full = out.n + 32;
        out.n += (n + m) as usize;
        left -= 8;
        if left <= 0 {
            return true;
        }
        let next = |x| _mm512_alignr_epi64::<1>(_mm512_setzero_si512(), x);
        (a, b, s) = (next(a), next(b), next(s));
    }
}

/// The same for any number of rows, one after the other. It is never needed in a game.
#[cold]
#[inline(never)]
unsafe fn long_list(low: __m512i, high: __m512i, first: u16, empty: u16, flip: [u8; 2], out: &mut Rows<u16>) {
    let mut p = [0u8; 128];
    _mm512_storeu_si512(p.as_mut_ptr() as *mut _, low);
    _mm512_storeu_si512(p.as_mut_ptr().add(64) as *mut _, high);
    let mut n = 0;
    for s in 0..64 {
        let man = (p[64 + s] >> 4) as usize;
        let mut x = p[s] as u32 | (p[64 + s] as u32 & 15) << 8;
        while x != 0 {
            let i = x.trailing_zeros() as usize;
            x &= x - 1;
            for v in 0..2 {
                out.row[v][n] = first + MAN.0[16 * v + man] + (s ^ flip[v] as usize) as u16 * 12 + LOOKER.0[v][i];
            }
            n += 1;
        }
    }
    for v in 0..2 {
        out.row[v][n..n + 32].fill(empty);
    }
    (out.n, out.full) = (n, n + 32);
}

/// Contacts that go and come from one picture to another; `first`: their first row, if the network has any. Behind both lists stand
/// empty rows (see `list`).
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub unsafe fn contacts(first: Option<u32>, empty: u16, old: [__m512i; 2], new: [__m512i; 2], flip: [u8; 2], out: &mut Change<u16>) {
    let Some(first) = first.map(|x| x as u16) else {
        return (out.go.n, out.come.n, out.go.full, out.come.full) = (0, 0, 0, 0);
    };
    let man = _mm512_set1_epi8(-16);
    // Squares where the same man stands as before; on the others everything goes and everything comes.
    let same = _mm512_testn_epi8_mask(_mm512_xor_si512(old[1], new[1]), man);
    let keep = |x| _mm512_maskz_mov_epi8(same, x);
    // a without b, and the upper half of `high` stays the man of a.
    let low = |a: [__m512i; 2], b: [__m512i; 2]| _mm512_andnot_si512(keep(b[0]), a[0]);
    let high = |a: [__m512i; 2], b: [__m512i; 2]| _mm512_andnot_si512(_mm512_andnot_si512(man, keep(b[1])), a[1]);
    let turned = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi16(flip[0] as i16)), _mm256_set1_epi16(flip[1] as i16));
    let (a, b) = (low(old, new), high(old, new));
    if !list(a, b, first, empty, turned, &mut out.go) {
        long_list(a, b, first, empty, flip, &mut out.go);
    }
    let (a, b) = (low(new, old), high(new, old));
    if !list(a, b, first, empty, turned, &mut out.come) {
        long_list(a, b, first, empty, flip, &mut out.come);
    }
}

/// The pawns that can make a pair with one on this square: white ones, and black ones that do not stand on the second rank. With them 17 and 15 places
/// are enough, so that all rows of a pawn lie in one line of memory.
pub struct Partners {
    around: [[Bb; 2]; 64],
    /// For each way round (0, 7, 56, 63) and each pawn (colour, square): the rows with white pawns, from place 17 on with black ones.
    row: Vec<Table<[u16; 32]>>,
}
const WAYS: [usize; 4] = [0, 7, 56, 63];
impl Partners {
    /// `partner`: see `rel::Rel`; `first` is added to it.
    pub fn new(first: u16, empty: u16, partner: &[[u16; 96]]) -> Partners {
        let mut p = Partners { around: [[0; 2]; 64], row: Vec::new() };
        for s in 0..64 {
            let file = FILE_A << (s % 8);
            let near = (file | (file & !FILE_A) >> 1 | (file & !FILE_H) << 1) & !EDGES & !bit(s);
            p.around[s] = [near, near & !(RANK_1 << 8)];
        }
        for flip in WAYS {
            let v = (flip >= 56) as usize;
            for c in 0..2 {
                for s in 8..56 {
                    let mut t = [empty; 32];
                    for d in 0..2 {
                        let mut x = p.around[s][d];
                        let mut i = 17 * d;
                        while x != 0 {
                            t[i] = first + partner[(c ^ v) * 48 + (s ^ flip) - 8][(d ^ v) * 48 + (pop(&mut x) ^ flip) - 8];
                            i += 1;
                        }
                    }
                    p.row.push(Table(t));
                }
            }
        }
        p
    }

    /// The pairs of a pawn of colour c on s with the pawns `left`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add<T: Number>(&self, first: u32, partner: &[[u16; 96]], s: usize, c: usize, left: Pawns, flip: [u8; 2], none: __m512i, out: &mut Rows<T>) {
        let around = self.around.get_unchecked(s);
        let m = _pext_u64(left[0], around[0]) as u32 | (_pext_u64(left[1], around[1]) as u32) << 17;
        for v in 0..2 {
            let t = self.row.as_ptr().add(way(flip[v]) * 96 + c * 48 + s - 8);
            let t = _mm512_load_si512(t as *const _);
            let to = out.row[v].as_mut_ptr().add(out.n);
            if std::mem::size_of::<T>() == 2 {
                _mm512_storeu_si512(to as *mut _, _mm512_mask_compress_epi16(none, m, t));
            } else {
                // Rows of 32 bits: the table has their numbers without `first`.
                let (x, here, plus) = (_mm512_maskz_compress_epi16(m, t), _bzhi_u32(!0, m.count_ones()), _mm512_set1_epi32(first as i32));
                let part = |k: u32, x| _mm512_mask_add_epi32(none, k as u16, _mm512_cvtepu16_epi32(x), plus);
                _mm512_storeu_si512(to as *mut _, part(here, _mm512_castsi512_si256(x)));
                _mm512_storeu_si512(to.add(16) as *mut _, part(here >> 16, _mm512_extracti64x4_epi64::<1>(x)));
            }
        }
        out.full = out.n + 32;
        out.n += m.count_ones() as usize;
        let mut rare = left[1] & around[0] & RANK_1 << 8;
        while rare != 0 {
            let q = pop(&mut rare);
            for v in 0..2 {
                let f = flip[v] as usize;
                let w = f >> 5;
                out.row[v][out.n] = T::of(first + partner[(c ^ w) * 48 + (s ^ f) - 8][(1 ^ w) * 48 + (q ^ f) - 8] as u32);
            }
            out.n += 1;
        }
    }
}

/// Pawn pairs that go and come: one pawn after the other goes, with its pairs, then one after the other comes.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn pawn_pairs<T: Number>(p: &Partners, first: u32, partner: &[[u16; 96]], empty: u32, old: Pawns, new: Pawns, flip: [u8; 2], out: &mut Change<T>) {
    let (old, new) = (old.map(|x| x & !EDGES), new.map(|x| x & !EDGES));
    let none = if std::mem::size_of::<T>() == 2 { _mm512_set1_epi16(empty as i16) } else { _mm512_set1_epi32(empty as i32) };
    let gone = [old[0] & !new[0], old[1] & !new[1]];
    let mut left = old;
    let mut x = gone[0] | gone[1];
    while x != 0 {
        let s = x.trailing_zeros() as usize;
        left = left.map(|y| y & !(x & x.wrapping_neg()));
        x &= x - 1;
        p.add(first, partner, s, (gone[1] >> s & 1) as usize, left, flip, none, &mut out.go);
    }
    let come = [new[0] & !old[0], new[1] & !old[1]];
    let mut x = come[0] | come[1];
    while x != 0 {
        let s = x.trailing_zeros() as usize;
        p.add(first, partner, s, (come[1] >> s & 1) as usize, left, flip, none, &mut out.come);
        left = [0, 1].map(|c| left[c] | x & x.wrapping_neg() & come[c]);
        x &= x - 1;
    }
}
