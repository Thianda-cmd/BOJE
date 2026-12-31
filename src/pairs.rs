//! True pairs with AVX-512: which go and come, direction by direction (folded.rs says why, and how the rows are numbered). A position
//! is sixteen sets of squares: along which direction the man on a square is looked at. A pair stays from one position to another if
//! both men stay and nothing stood between them before or stands there now: one fill, from the men that stay through the squares that
//! are empty in both, finds all of them. What is left over goes or comes; from where each of those looks comes is found by walking
//! back from all targets at once.

use crate::face::{by_square, least, spots, squares};
use crate::folded::*;
use crate::kept::{Change, Pawns};
use crate::position::Position;
use crate::types::*;
use crate::wide::{Men, Sets};
use core::arch::x86_64::*;

#[inline(always)]
unsafe fn load<T>(x: *const T) -> __m512i {
    _mm512_loadu_si512(x as *const _)
}
#[inline(always)]
unsafe fn set(x: Bb) -> __m512i {
    _mm512_set1_epi64(x as i64)
}

const A: Bb = FILE_A;
const H: Bb = FILE_H;
const R1: Bb = RANK_1;
const R8: Bb = RANK_1 << 56;
const AB: Bb = A | A << 1;
const GH: Bb = H | H >> 1;
const R12: Bb = R1 | R1 << 8;
const R78: Bb = R8 | R8 >> 8;
/// Rotations to the left for one step, and what does not wrap around.
static TURNS: Table<[[u64; 8]; 2]> = Table([[8, 56, 1, 63, 9, 55, 7, 57], [17, 47, 15, 49, 10, 54, 6, 58]]);
static KEEP: Table<[[u64; 8]; 2]> = Table([
    [!R1, !R8, !A, !H, !(A | R1), !(H | R8), !(H | R1), !(A | R8)],
    [!(A | R12), !(H | R78), !(H | R12), !(A | R78), !(AB | R1), !(GH | R8), !(GH | R1), !(AB | R8)],
]);
const STEPS: [i8; 16] = [8, -8, 1, -1, 9, -9, 7, -7, 17, -17, 15, -15, 10, -10, 6, -6];
static STEP: Table<[i8; 16]> = Table(STEPS);
/// The directions with a negative step: of two men that look at each other the one with the larger square is not looked for.
const ODD: __mmask8 = 0xAA;

/// One step along each of the eight directions after going on through empty squares as far as possible.
#[inline(always)]
unsafe fn seen_from(from: __m512i, empty: Bb) -> __m512i {
    let (one, keep) = (load(TURNS.0[0].as_ptr()), load(KEEP.0[0].as_ptr()));
    let two = _mm512_add_epi64(one, one);
    let four = _mm512_add_epi64(two, two);
    let way = _mm512_and_si512(set(empty), keep);
    let way2 = _mm512_and_si512(way, _mm512_rolv_epi64(way, one));
    let way4 = _mm512_and_si512(way2, _mm512_rolv_epi64(way2, two));
    let grow = |from, way, by| _mm512_ternarylogic_epi64::<0xF8>(from, way, _mm512_rolv_epi64(from, by));
    let x = grow(grow(grow(from, way, one), way2, two), way4, four);
    _mm512_and_si512(_mm512_rolv_epi64(x, one), keep)
}
#[inline(always)]
unsafe fn jumped(from: __m512i) -> __m512i {
    _mm512_and_si512(_mm512_rolv_epi64(from, load(TURNS.0[1].as_ptr())), load(KEEP.0[1].as_ptr()))
}

/// The picture of a position. Kings look, but nobody looks at them.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub unsafe fn web(p: &Position) -> [__m512i; 2] {
    let (types, colors) = (&p.types, &p.colors);
    let occ = colors[0] | colors[1];
    let men = occ & !types[KING];
    let targets = set(men);
    // Rooks and queens on lines, bishops and queens on diagonals.
    let long = _mm512_mask_set1_epi64(set(types[ROOK] | types[QUEEN]), 0xF0, (types[BISHOP] | types[QUEEN]) as i64);
    let far = _mm512_and_si512(seen_from(long, !occ), _mm512_mask_andnot_epi64(targets, ODD, long, targets));
    let (one, keep) = (load(TURNS.0[0].as_ptr()), load(KEEP.0[0].as_ptr()));
    let step = |x| _mm512_and_si512(_mm512_rolv_epi64(x, one), keep);
    let rays = _mm512_ternarylogic_epi64::<0xF8>(far, step(set(types[KING])), targets);
    // White's pawns go along +9 and +7, Black's along -9 and -7.
    let pawn = _mm512_mask_set1_epi64(_mm512_maskz_set1_epi64(0x50, (types[PAWN] & colors[0]) as i64), 0xA0, (types[PAWN] & colors[1]) as i64);
    let aims = types[KNIGHT] | types[ROOK];
    let aims = _mm512_mask_set1_epi64(set(aims | types[PAWN] & colors[1]), ODD, aims as i64);
    let rays = _mm512_ternarylogic_epi64::<0xF8>(rays, step(pawn), aims);
    let knights = set(types[KNIGHT]);
    [rays, _mm512_and_si512(jumped(knights), _mm512_mask_andnot_epi64(targets, ODD, knights, targets))]
}

/// Which of eight neighbouring plies is most like the new position (as `face::nearest`).
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub unsafe fn nearest(new: [__m512i; 2], pawns: Pawns, webs: *const Sets, others: *const Pawns) -> Option<usize> {
    let part = |i: usize| {
        let old = (*webs.add(i)).get();
        _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(new[0], old[0])), _mm512_popcnt_epi64(_mm512_xor_si512(new[1], old[1])))
    };
    least(part, pawns, others)
}

/// From "first the 32 that go, then the 32 that come" to an order from which the unpacking of bytes makes lists: each lane has four of the first sixteen
/// that go, four of the others, four of the first sixteen that come, four of the others.
static MIXED: Table<[u32; 16]> = Table([0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]);

#[inline(always)]
unsafe fn table16<T>(t: *const T) -> __m512i {
    _mm512_broadcast_i32x4(_mm_loadu_si128(t as *const _))
}

/// The pairs that go and come, as far as they are not pawn pairs. `none`: the empty row.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub unsafe fn changes(none: u32, old: ([__m512i; 2], __m512i), new: ([__m512i; 2], __m512i), flip: [u8; 2], out: &mut Change<u32>) {
    let empty = _mm512_set1_epi8(NO_PIECE as i8);
    // The men that stay, and the pairs among them that hold in both positions.
    let (free_old, free_new) = (_mm512_cmpeq_epi8_mask(old.1, empty), _mm512_cmpeq_epi8_mask(new.1, empty));
    let stay = _mm512_mask_cmpeq_epi8_mask(!free_new, old.1, new.1);
    let men = set(stay);
    let rays = _mm512_and_si512(seen_from(men, free_old & free_new), men);
    let jumps = _mm512_and_si512(jumped(men), men);
    let side = |x: [__m512i; 2]| {
        let (a, b) = (by_square(_mm512_andnot_si512(rays, x[0])), by_square(_mm512_andnot_si512(jumps, x[1])));
        let some = _mm512_test_epi8_mask(_mm512_or_si512(a, b), _mm512_set1_epi8(-1));
        let together = |x| _mm512_maskz_compress_epi8(some, x);
        ([together(a), together(b), together(squares())], some.count_ones() as i32)
    };
    let ((mut go, n_go), (mut come, n_come)) = (side(old.0), side(new.0));
    let mut left = n_go.max(n_come);
    (out.go.n, out.come.n) = (0, 0);
    let bytes = |x: __m512i| _mm512_castsi512_si128(x);
    let number = |x: __m512i| _mm_cvtsi128_si64(bytes(x)) as u64;
    let empty_row = _mm512_set1_epi32(none as i32);
    loop {
        // ---- eight squares of each list: every bit becomes a byte (number of the square << 4 | direction)
        let q = [number(go[0]), number(go[1]), number(come[0]), number(come[1])];
        let n = q.map(|x| x.count_ones());
        let (g, c) = (n[0] + n[1], n[2] + n[3]);
        if g > 32 || c > 32 {
            return long_way(none, old, new, flip, out);
        }
        let (lines, leaps) = (spots(0), spots(1));
        let entries = |i: usize| _mm512_mask_expand_epi8(_mm512_maskz_compress_epi8(q[i], lines), !0u64 << n[i], _mm512_maskz_compress_epi8(q[i + 1], leaps));
        let e = _mm512_inserti64x4::<1>(entries(0), _mm512_castsi512_si256(entries(2)));
        let e = _mm512_permutexvar_epi32(load(MIXED.0.as_ptr()), e);
        // ---- target and looker: squares below 64 are on the old board, from 64 on on the new one
        let later = _mm512_set_epi64(-1, 0, -1, 0, -1, 0, -1, 0);
        let table = _mm_unpacklo_epi64(bytes(go[2]), _mm_or_si128(bytes(come[2]), _mm_set1_epi8(64)));
        let low = _mm512_set1_epi8(15);
        let which = _mm512_and_si512(_mm512_srli_epi16::<4>(_mm512_ternarylogic_epi64::<0xF8>(e, later, _mm512_set1_epi8(-128))), low);
        let to = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(table), which);
        let step = _mm512_shuffle_epi8(table16(STEP.0.as_ptr()), e);
        let man = |at| _mm512_permutex2var_epi8(old.1, at, new.1);
        // Is the first square empty, the second one, ...? All are asked at once, no answer waits for the one before; the squares behind the
        // looker, or beside the board, get answers too, but nobody listens to them. (Nor to the places that no pair has: they become empty rows at the end.)
        let mut at = _mm512_sub_epi8(to, step);
        let mut from = at;
        let mut on = _mm512_cmpeq_epi8_mask(man(at), empty);
        for _ in 0..6 {
            at = _mm512_sub_epi8(at, step);
            from = _mm512_mask_mov_epi8(from, on, at);
            on &= _mm512_cmpeq_epi8_mask(man(at), empty);
        }
        let looker = man(from);
        let target = man(to);
        // ---- the number within the block: 6 bits for the looker's square, 5 for the line and the place on it or for the direction
        let code = _mm512_ternarylogic_epi64::<0xF8>(_mm512_shuffle_epi8(table16(CODE.0.as_ptr()), looker), e, low);
        let on_file = _mm512_cmplt_epu8_mask(code, _mm512_set1_epi8(2));
        let spot = _mm512_mask_srli_epi16_bytes(to, on_file);
        let sub = _mm512_ternarylogic_epi64::<0xF8>(_mm512_permutexvar_epi8(code, load(BEGIN.0.as_ptr())), spot, _mm512_permutexvar_epi8(code, load(PLACE.0.as_ptr())));
        let zero = _mm512_setzero_si512();
        for v in 0..2 {
            let turn = _mm512_permutexvar_epi8(code, load(TURNED.0[way(flip[v])].as_ptr()));
            let block = _mm512_add_epi8(_mm512_shuffle_epi8(table16(LOOKER.0[v].as_ptr()), looker), _mm512_shuffle_epi8(table16(TARGET.0[v].as_ptr()), target));
            let at = _mm512_xor_si512(from, _mm512_set1_epi8(flip[v] as i8));
            // three bytes of the row's number
            let b0 = _mm512_ternarylogic_epi64::<0xF6>(_mm512_and_si512(_mm512_slli_epi16::<5>(at), _mm512_set1_epi8(-32)), sub, turn);
            let b1 = _mm512_ternarylogic_epi64::<0xF8>(_mm512_and_si512(_mm512_srli_epi16::<3>(at), _mm512_set1_epi8(7)), _mm512_slli_epi16::<3>(block), _mm512_set1_epi8(-8));
            let b2 = _mm512_and_si512(_mm512_srli_epi16::<5>(block), _mm512_set1_epi8(1));
            let (x, y) = (_mm512_unpacklo_epi8(b0, b1), _mm512_unpackhi_epi8(b0, b1));
            let (s, t) = (_mm512_unpacklo_epi8(b2, zero), _mm512_unpackhi_epi8(b2, zero));
            let (here_g, here_c) = (_bzhi_u32(!0, g), _bzhi_u32(!0, c));
            let put = |list: &mut [u32], at: usize, k: u32, x| _mm512_storeu_si512(list.as_mut_ptr().add(at) as *mut _, _mm512_mask_mov_epi32(empty_row, k as u16, x));
            put(&mut out.go.row[v], out.go.n, here_g, _mm512_unpacklo_epi16(x, s));
            put(&mut out.go.row[v], out.go.n + 16, here_g >> 16, _mm512_unpackhi_epi16(x, s));
            put(&mut out.come.row[v], out.come.n, here_c, _mm512_unpacklo_epi16(y, t));
            put(&mut out.come.row[v], out.come.n + 16, here_c >> 16, _mm512_unpackhi_epi16(y, t));
        }
        (out.go.full, out.come.full) = (out.go.n + 32, out.come.n + 32);
        out.go.n += g as usize;
        out.come.n += c as usize;
        left -= 8;
        if left <= 0 {
            return;
        }
        let next = |x: [__m512i; 3]| x.map(|x| _mm512_alignr_epi64::<1>(_mm512_setzero_si512(), x));
        (go, come) = (next(go), next(come));
    }
}

/// Bytes moved down by three bits where the mask is set.
#[allow(non_snake_case)]
#[inline(always)]
unsafe fn _mm512_mask_srli_epi16_bytes(x: __m512i, m: __mmask64) -> __m512i {
    _mm512_mask_blend_epi8(m, x, _mm512_srli_epi16::<3>(x))
}

/// The same pair by pair, for any number of them. Never needed in a game.
#[cold]
#[inline(never)]
unsafe fn long_way(none: u32, old: ([__m512i; 2], __m512i), new: ([__m512i; 2], __m512i), flip: [u8; 2], out: &mut Change<u32>) {
    let (mut a, mut b) = ((Sets::EMPTY, Men::EMPTY), (Sets::EMPTY, Men::EMPTY));
    a.0.set(old.0);
    a.1.set(old.1);
    b.0.set(new.0);
    b.1.set(new.1);
    let list = |x: &(Sets, Men)| {
        let mut l = Vec::new();
        for e in 0..16 {
            let mut s = x.0 .0[e / 8][e % 8];
            while s != 0 {
                let to = pop(&mut s);
                let mut from = (to as i32 - STEPS[e] as i32) as usize;
                while x.1 .0[from] == NO_PIECE {
                    from = (from as i32 - STEPS[e] as i32) as usize;
                }
                let (f, t) = (x.1 .0[from] as usize, x.1 .0[to] as usize);
                l.push([0, 1].map(|v| place(f >> 3 ^ v, f & 7, from ^ flip[v] as usize, t >> 3 ^ v, t & 7, to ^ flip[v] as usize) as u32));
            }
        }
        l
    };
    let (go, come) = (list(&a), list(&b));
    for (l, other, to) in [(&go, &come, &mut out.go), (&come, &go, &mut out.come)] {
        let l: Vec<_> = l.iter().filter(|x| !other.contains(x)).collect();
        for v in 0..2 {
            for (i, x) in l.iter().enumerate() {
                to.row[v][i] = x[v];
            }
            to.row[v][l.len()..l.len() + 32].fill(none);
        }
        (to.n, to.full) = (l.len(), l.len() + 32);
    }
}
