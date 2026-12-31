//! Which relations go and come from one position to another, and how they are added, on any processor; AVX2 takes four sets of squares
//! or 32 weights at a time. (With AVX-512: wide.rs. Who asks: kept.rs. Which rows there are: rel.rs and folded.rs.)
//!
//! A position is sixteen sets of squares. With true pairs they say along which of sixteen directions the man on a square is looked
//! at, with contacts which of twelve kinds of men look at him. What both positions have is found for all squares at once. The rest
//! goes or comes, square by square: there are about ten such looks between two positions of a search.

use crate::facts;
use crate::folded::{way, Table, BEGIN, BLOCK, CODE, LOOKER, TARGET, TURNED};
use crate::kept::{pawns_of, same_way, Change, Pawns, Rows, Sum, EDGES, MOST};
use crate::position::Position;
use crate::rel::{Rel, Row, RELW};
use crate::types::*;

use four::Four;

/// Four sets of squares, one for each of four directions.
#[cfg(target_feature = "avx2")]
mod four {
    use super::{Bb, Pawns, Sets};
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Four(__m256i);

    // SAFETY, for all of this: AVX2 is there, and memory is touched only through references to whole arrays.
    impl Four {
        #[inline(always)]
        pub fn new(x: &[Bb; 4]) -> Four {
            Four(unsafe { _mm256_loadu_si256(x.as_ptr() as *const _) })
        }
        #[inline(always)]
        pub fn all(x: Bb) -> Four {
            Four(unsafe { _mm256_set1_epi64x(x as i64) })
        }
        #[inline(always)]
        pub fn store(self, to: &mut [Bb; 4]) {
            unsafe { _mm256_storeu_si256(to.as_mut_ptr() as *mut _, self.0) }
        }
        /// Each set moved to higher or to lower squares.
        #[inline(always)]
        pub fn up(self, by: Four) -> Four {
            Four(unsafe { _mm256_sllv_epi64(self.0, by.0) })
        }
        #[inline(always)]
        pub fn down(self, by: Four) -> Four {
            Four(unsafe { _mm256_srlv_epi64(self.0, by.0) })
        }
        #[inline(always)]
        pub fn without(self, x: Four) -> Four {
            Four(unsafe { _mm256_andnot_si256(x.0, self.0) })
        }
        /// A bit for each set that is not empty.
        #[inline(always)]
        pub fn some(self) -> u32 {
            unsafe { _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(self.0, _mm256_setzero_si256()))) as u32 ^ 15 }
        }
    }
    impl std::ops::BitAnd for Four {
        type Output = Four;
        #[inline(always)]
        fn bitand(self, x: Four) -> Four {
            Four(unsafe { _mm256_and_si256(self.0, x.0) })
        }
    }
    impl std::ops::BitOr for Four {
        type Output = Four;
        #[inline(always)]
        fn bitor(self, x: Four) -> Four {
            Four(unsafe { _mm256_or_si256(self.0, x.0) })
        }
    }

    /// The number of the most similar of eight plies. What differs is counted in bytes: nearly as good a measure as the bits, and
    /// much cheaper here. (A byte on the first or last rank of the pawns: another way round.)
    #[inline(always)]
    pub fn nearest(new: &[Four; 4], new_pawns: &Pawns, sets: &[Sets; 8], pawns: &[Pawns; 8]) -> usize {
        const PAWNS: u64 = u64::from_le_bytes([60, 4, 4, 4, 4, 4, 4, 60]);
        unsafe {
            let new_pawns = _mm_loadu_si128(new_pawns.as_ptr() as *const _);
            let of = |i: usize| {
                let equal = |k: usize| _mm256_cmpeq_epi8(new[k].0, _mm256_loadu_si256(sets[i].0[k].as_ptr() as *const _));
                let x = _mm256_add_epi8(_mm256_add_epi8(equal(0), equal(1)), _mm256_add_epi8(equal(2), equal(3)));
                let same = _mm_cmpeq_epi8(new_pawns, _mm_loadu_si128(pawns[i].as_ptr() as *const _));
                let men = _mm256_zextsi128_si256(_mm_andnot_si128(same, _mm_set1_epi64x(PAWNS as i64)));
                _mm256_sad_epu8(_mm256_add_epi8(_mm256_add_epi8(x, _mm256_set1_epi8(4)), men), _mm256_setzero_si256())
            };
            // Four counts in the four words of each lane, then all lanes together.
            let four = |i: usize| {
                let two = |i: usize| _mm256_or_si256(of(i), _mm256_slli_epi64::<16>(of(i + 1)));
                _mm256_or_si256(two(i), _mm256_slli_epi64::<32>(two(i + 2)))
            };
            let (a, b) = (four(0), four(4));
            let x = _mm256_add_epi16(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
            let x = _mm_add_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
            _mm_cvtsi128_si32(_mm_minpos_epu16(x)) as usize >> 16
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
mod four {
    use super::{Bb, Pawns, Sets};
    use std::array::from_fn;

    #[derive(Clone, Copy)]
    pub struct Four([Bb; 4]);

    impl Four {
        #[inline(always)]
        pub fn new(x: &[Bb; 4]) -> Four {
            Four(*x)
        }
        #[inline(always)]
        pub fn all(x: Bb) -> Four {
            Four([x; 4])
        }
        #[inline(always)]
        pub fn store(self, to: &mut [Bb; 4]) {
            *to = self.0;
        }
        /// Each set moved to higher or to lower squares.
        #[inline(always)]
        pub fn up(self, by: Four) -> Four {
            Four(from_fn(|i| self.0[i] << by.0[i]))
        }
        #[inline(always)]
        pub fn down(self, by: Four) -> Four {
            Four(from_fn(|i| self.0[i] >> by.0[i]))
        }
        #[inline(always)]
        pub fn without(self, x: Four) -> Four {
            Four(from_fn(|i| self.0[i] & !x.0[i]))
        }
        /// A bit for each set that is not empty.
        #[inline(always)]
        pub fn some(self) -> u32 {
            (0..4).fold(0, |m, i| m | ((self.0[i] != 0) as u32) << i)
        }
    }
    impl std::ops::BitAnd for Four {
        type Output = Four;
        #[inline(always)]
        fn bitand(self, x: Four) -> Four {
            Four(from_fn(|i| self.0[i] & x.0[i]))
        }
    }
    impl std::ops::BitOr for Four {
        type Output = Four;
        #[inline(always)]
        fn bitor(self, x: Four) -> Four {
            Four(from_fn(|i| self.0[i] | x.0[i]))
        }
    }

    /// The number of the most similar of eight plies, by the bits that differ.
    #[inline(always)]
    pub fn nearest(new: &[Four; 4], new_pawns: &Pawns, sets: &[Sets; 8], pawns: &[Pawns; 8]) -> usize {
        let of = |i: usize| {
            let looks: u32 = (0..16).map(|k| (new[k / 4].0[k % 4] ^ sets[i].0[k / 4][k % 4]).count_ones()).sum();
            let men = (pawns[i][0] ^ new_pawns[0]).count_ones() + (pawns[i][1] ^ new_pawns[1]).count_ones();
            (looks + 4 * men) << 3 | i as u32
        };
        (0..8).fold(u32::MAX, |best, i| best.min(of(i))) as usize % 8
    }
}

/// True pairs: the men that are looked at along four lines up the board (see `WAYS`), four lines down, four jumps up, four jumps
/// down. Contacts: the men that each of the twelve kinds of `facts::Sets` looks at, and nothing.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Sets([[Bb; 4]; 4]);

impl Sets {
    pub const EMPTY: Sets = Sets([[0; 4]; 4]);
    #[inline(always)]
    fn get(&self) -> [Four; 4] {
        [0, 1, 2, 3].map(|i| Four::new(&self.0[i]))
    }
    #[inline(always)]
    fn set(&mut self, x: &[Four; 4]) {
        x.iter().zip(&mut self.0).for_each(|(x, to)| x.store(to));
    }
}

/// Who stands where, as `Position` begins.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Men {
    types: [Bb; 6],
    colors: [Bb; 2],
    board: [u8; 64],
}

impl Men {
    pub const EMPTY: Men = Men { types: [0; 6], colors: [0; 2], board: [NO_PIECE; 64] };
}

/// A new position.
pub struct Picture<'a> {
    sets: [Four; 4],
    p: &'a Position,
    pawns: Pawns,
}

impl Picture<'_> {
    #[inline(always)]
    pub fn new<'a>(r: &Rel, p: &'a Position, hits: &facts::Sets, flip: [u8; 2]) -> Picture<'a> {
        let sets = if r.pairs() {
            looked_at(p)
        } else {
            let (men, hits) = (Four::all(p.occ()), hits.as_chunks::<4>().0);
            [Four::new(&hits[0]) & men, Four::new(&hits[1]) & men, Four::new(&hits[2]) & men, Four::all(0)]
        };
        Picture { sets, p, pawns: pawns_of(p, flip) }
    }

    #[inline(always)]
    pub fn keep(&self, sets: &mut Sets, men: &mut Men, pawns: &mut Pawns) {
        sets.set(&self.sets);
        *men = Men { types: self.p.types, colors: self.p.colors, board: self.p.board };
        *pawns = self.pawns;
    }
}

// ---- directions

/// Files and ranks of a step along the four lines and of the four jumps up the board.
const WAYS: [(i32, i32); 8] = [(0, 1), (1, 0), (1, 1), (-1, 1), (1, 2), (-1, 2), (2, 1), (-2, 1)];
const fn times(n: i32, jumps: usize) -> [Bb; 4] {
    let mut t = [0; 4];
    let mut i = 0;
    while i < 4 {
        let (x, y) = WAYS[jumps * 4 + i];
        t[i] = (n * (8 * y + x)) as Bb;
        i += 1;
    }
    t
}
/// The squares of the board that a step up, a step down can lead to: the others are beyond its edge.
const fn inside(jumps: usize, up: bool) -> [Bb; 4] {
    let mut t = [0; 4];
    let mut i = 0;
    while i < 4 {
        // One or two files on one side.
        let x = if up { WAYS[jumps * 4 + i].0 } else { -WAYS[jumps * 4 + i].0 };
        t[i] = match x {
            1 => !FILE_A,
            2 => !(FILE_A | FILE_A << 1),
            -1 => !FILE_H,
            -2 => !(FILE_H | FILE_H >> 1),
            _ => !0,
        };
        i += 1;
    }
    t
}

/// One step along four lines (or four jumps), up the board or down.
#[inline(always)]
fn step<const JUMPS: usize, const UP: bool>(x: Four) -> Four {
    go::<UP>(x, &const { times(1, JUMPS) }) & Four::new(&const { inside(JUMPS, UP) })
}
#[inline(always)]
fn go<const UP: bool>(x: Four, by: &[Bb; 4]) -> Four {
    if UP { x.up(Four::new(by)) } else { x.down(Four::new(by)) }
}

/// What men see along four lines: from their squares through free ones as far as possible, and one step more.
#[inline(always)]
fn along<const UP: bool>(men: Four, free: Bb) -> Four {
    let (one, two, four) = (const { &times(1, 0) }, const { &times(2, 0) }, const { &times(4, 0) });
    let way = Four::all(free) & Four::new(&const { inside(0, UP) });
    let way2 = way & go::<UP>(way, one);
    let way4 = way2 & go::<UP>(way2, two);
    let x = men | way & go::<UP>(men, one);
    let x = x | way2 & go::<UP>(x, two);
    let x = x | way4 & go::<UP>(x, four);
    step::<0, UP>(x)
}

/// The sixteen sets for true pairs, as far as somebody has to look for them (folded.rs): of two men that look at each other the one
/// on the higher square does not; pawns look for knights, rooks and enemy pawns only. Kings look, but nobody looks at them.
#[inline(always)]
fn looked_at(p: &Position) -> [Four; 4] {
    let [pawns, knights, bishops, rooks, queens, kings] = p.types;
    let occ = p.occ();
    let men = Four::all(occ & !kings);
    let long = Four::new(&[rooks | queens, rooks | queens, bishops | queens, bishops | queens]);
    let (white, black) = (pawns & p.colors[WHITE], pawns & p.colors[BLACK]);
    let (kings, others, jumpers) = (Four::all(kings), knights | rooks, Four::all(knights));
    let up = (along::<true>(long, !occ) | step::<0, true>(kings)) & men;
    let down = along::<false>(long, !occ).without(long) | step::<0, false>(kings);
    [
        up | step::<0, true>(Four::new(&[0, 0, white, white])) & Four::all(others | black),
        down & men | step::<0, false>(Four::new(&[0, 0, black, black])) & Four::all(others),
        step::<1, true>(jumpers) & men,
        (step::<1, false>(jumpers) & men).without(jumpers),
    ]
}

/// The pairs that hold in both positions, and some that no one looks for: both men stay, and the squares between them are free
/// before and after.
#[inline(always)]
fn still_there(stay: Bb, free: Bb) -> [Four; 4] {
    let men = Four::all(stay);
    [along::<true>(men, free) & men, along::<false>(men, free) & men, step::<1, true>(men) & men, step::<1, false>(men) & men]
}

/// From which squares a man could look at this one along each of the sixteen directions; for jumps it is one at most.
static BEHIND: Table<[[Bb; 16]; 64]> = Table({
    let mut t = [[0; 16]; 64];
    let mut i = 0;
    while i < 64 * 16 {
        let (sq, d) = (i / 16, i % 16);
        let ((x, y), back) = (WAYS[d / 8 * 4 + d % 4], if d & 4 == 0 { -1 } else { 1 });
        let (mut file, mut rank) = ((sq % 8) as i32 + back * x, (sq / 8) as i32 + back * y);
        while file >= 0 && file < 8 && rank >= 0 && rank < 8 {
            t[sq][d] |= bit((8 * rank + file) as usize);
            if d >= 8 {
                break;
            }
            (file, rank) = (file + back * x, rank + back * y);
        }
        i += 1;
    }
    t
});

// ---- numbers of rows, always for both views at once: White's in the lower half of 64 bits, Black's in the upper one

const TWICE: u64 = 1 << 32 | 1;

/// By piece code: what a looker and the one he looks at add to the number of a true pair, and where the contacts of a man begin.
const fn by_piece(what: usize) -> [u64; 16] {
    let mut t = [0; 16];
    let mut i = 0;
    while i < 32 {
        let (v, pc) = (i / 16, i % 16);
        let x = match what {
            0 => LOOKER.0[v][pc] as usize * BLOCK,
            1 => TARGET.0[v][pc] as usize * BLOCK,
            _ => ((pc >> 3 ^ v) * 6 + (pc & 7)) * 64 * 12,
        };
        t[pc] |= (x as u64) << (32 * v);
        i += 1;
    }
    t
}
static LOOKS: [u64; 16] = by_piece(0);
static LOOKED_AT: [u64; 16] = by_piece(1);
static CONTACTS: [u64; 16] = by_piece(2);

/// The last eleven bits of a true pair's number, without the looker's square and the place on the line: for each pair of ways round
/// (1: White sees the files mirrored, 2: Black does) and by code of the direction. The code is that of folded.rs, but the directions
/// come in the order of `Sets`.
static TURN: [[u64; 32]; 4] = {
    const ORDER: [usize; 16] = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15];
    let mut t = [[0; 32]; 4];
    let mut i = 0;
    while i < 4 * 32 * 2 {
        let (ways, code, v) = (i / 64, i / 2 % 32, i % 2);
        let flip = (56 * v + 7 * (ways >> v & 1)) as u8;
        let code_there = if code < 16 { ORDER[code] } else { code & 24 | ORDER[code & 7] };
        let x = (BEGIN.0[code_there] ^ TURNED.0[way(flip)][code_there]) as u64 | (flip as u64) << 5;
        t[ways][code] |= x << (32 * v);
        i += 1;
    }
    t
};

/// The rows of a true pair as both sides see it (`folded::place`): piece codes and squares of the looker and of the one he looks
/// at, direction in the order of `Sets`.
#[inline(always)]
fn pair(turn: &[u64; 32], looker: usize, from: usize, target: usize, to: usize, d: usize) -> u64 {
    let code = CODE.0[looker & 15] as usize | d;
    // The place on the line counts only for long-range men.
    let spot = if code >= 8 { 0 } else if d % 4 == 0 { to / 8 } else { to % 8 };
    LOOKS[looker & 15] + LOOKED_AT[target & 15] + ((from << 5 | spot) as u64 * TWICE ^ turn[code & 31])
}

/// Writes numbers of rows into a list, for both views.
struct Pen<'a> {
    to: &'a mut Rows<u32>,
    n: usize,
}

impl Pen<'_> {
    #[inline(always)]
    fn write(&mut self, rows: u64) {
        debug_assert!(self.n < MOST);
        // SAFETY: there are never more than `MOST` relations at once.
        unsafe {
            *self.to.row[0].get_unchecked_mut(self.n) = rows as u32;
            *self.to.row[1].get_unchecked_mut(self.n) = (rows >> 32) as u32;
        }
        self.n += 1;
    }

    /// Calls `f` for every square of sixteen sets, with the number of the set, and writes down what it says.
    #[inline(always)]
    fn each(&mut self, sets: &[Four; 4], f: impl Fn(usize, usize) -> u64) {
        let mut some = (0..4).fold(0, |m, i| m | sets[i].some() << (4 * i));
        let mut all = Sets::EMPTY;
        all.set(sets);
        while some != 0 {
            let i = some.trailing_zeros() as usize % 16;
            some &= some - 1;
            let mut left = all.0[i / 4][i % 4];
            loop {
                self.write(f(i, left.trailing_zeros() as usize % 64));
                left &= left.wrapping_sub(1);
                if left == 0 {
                    break;
                }
            }
        }
    }

    /// The pairs of the pawn of colour c on s with the pawns `left` on its own file and beside it.
    #[inline(always)]
    fn pawn(&mut self, partner: &[[u16; 96]], first: u32, (c, s): (usize, usize), left: Pawns, flip: [u8; 2]) {
        let file = FILE_A << (s % 8);
        let near = file | (file & !FILE_A) >> 1 | (file & !FILE_H) << 1;
        let number = |v: usize, c: usize, s: usize| (c ^ v) * 48 + (s ^ flip[v] as usize) - 8;
        let me = [&partner[number(0, c, s)], &partner[number(1, c, s)]];
        for d in 0..2 {
            let mut x = left[d] & near;
            while x != 0 {
                let q = pop(&mut x);
                self.write(first as u64 * TWICE + (me[0][number(0, d, q)] as u64 | (me[1][number(1, d, q)] as u64) << 32));
            }
        }
    }

    /// Empty rows behind the list: enough for nearly every other one that is longer (`add`).
    #[inline(always)]
    fn end(self, none: u32) {
        let (n, full) = (self.n, self.n + 16);
        self.to.row.iter_mut().for_each(|row| row[n..full].copy_from_slice(&[none; 16]));
        (self.to.n, self.to.full) = (n, full);
    }
}

// ---- what kept.rs asks for

pub type Changes = Change<u32>;

/// (Nothing: what is known about the network's rows is enough.)
pub struct Tables;

impl Tables {
    pub fn new(_pairs: bool, _pawns: Option<u32>, _none: u32, _partner: &[[u16; 96]]) -> Tables {
        Tables
    }
}

/// Which of eight neighbouring plies is most like the new position: by what differs in their sets, and four for each pawn that is
/// not the same (a pawn has about four pairs). None if the best one was seen another way round.
#[inline(always)]
pub fn nearest(_: &Rel, new: &Picture, sets: &[Sets], pawns: &[Pawns]) -> Option<usize> {
    let i = four::nearest(&new.sets, &new.pawns, sets.try_into().unwrap(), pawns.try_into().unwrap());
    same_way(&pawns[i], &new.pawns).then_some(i)
}

/// The rows of all looks in `sets`, where these men stand.
#[inline(always)]
fn write_looks(r: &Rel, sets: &[Four; 4], board: &[u8; 64], occ: Bb, flip: [u8; 2], pen: &mut Pen) {
    if r.pairs() {
        let turn = &TURN[(flip[0] & 1 | (flip[1] & 1) << 1) as usize];
        pen.each(sets, |d, to| {
            // The nearest man behind: the highest one below, or the lowest one above.
            let line = BEHIND.0[to][d] & occ;
            let from = if d & 4 == 0 { 63 ^ line.leading_zeros() } else { line.trailing_zeros() } as usize % 64;
            pair(turn, board[from] as usize, from, board[to] as usize, to, d)
        });
    } else if let Some(first) = r.contact {
        // By number of the set: the kind of looker.
        const KINDS: [usize; 6] = [ROOK, QUEEN, BISHOP, KNIGHT, PAWN, KING];
        let (first, turn) = (first as u64 * TWICE, flip[0] as u64 | (flip[1] as u64) << 32);
        pen.each(sets, |i, s| {
            let looker = KINDS[i / 2 % 6] as u64 * TWICE + (6 << (32 * (i % 2 ^ 1)));
            first + CONTACTS[board[s] as usize & 15] + (s as u64 * TWICE ^ turn) * 12 + looker
        });
    }
}

/// The rows that go and come from an old position (who looks at whom, who stands where, the pawns) to the new one.
pub fn changes(r: &Rel, (sets, men, pawns): (&Sets, &Men, Pawns), new: &Picture, flip: [u8; 2], out: &mut Changes) {
    let (old, p) = (sets.get(), new.p);
    let (occ, occ_old) = (p.occ(), men.colors[0] | men.colors[1]);
    // The squares on which the same man stands as before.
    let stay = (0..6).fold(0, |x, k| x | men.types[k] & p.types[k]) & (men.colors[0] & p.colors[0] | men.colors[1] & p.colors[1]);
    let same = if r.pairs() { still_there(stay, !(occ | occ_old)) } else { [0, 1, 2, 3].map(|i| old[i] & new.sets[i] & Four::all(stay)) };
    let rest = |x: &[Four; 4]| [0, 1, 2, 3].map(|i| x[i].without(same[i]));
    let (mut go, mut come) = (Pen { to: &mut out.go, n: 0 }, Pen { to: &mut out.come, n: 0 });
    write_looks(r, &rest(&old), &men.board, occ_old, flip, &mut go);
    write_looks(r, &rest(&new.sets), &p.board, occ, flip, &mut come);
    if let Some(first) = r.pawns.filter(|_| pawns != new.pawns) {
        // One pawn after the other goes, with its pairs, then one after the other comes.
        let (old, new) = (pawns.map(|x| x & !EDGES), new.pawns.map(|x| x & !EDGES));
        let mut left = old;
        for c in 0..2 {
            let mut x = old[c] & !new[c];
            while x != 0 {
                let s = pop(&mut x);
                left[c] ^= bit(s);
                go.pawn(&r.partner, first, (c, s), left, flip);
            }
        }
        for c in 0..2 {
            let mut x = new[c] & !old[c];
            while x != 0 {
                let s = pop(&mut x);
                come.pawn(&r.partner, first, (c, s), left, flip);
                left[c] ^= bit(s);
            }
        }
    }
    let none = r.rows().len() as u32 - 1;
    go.end(none);
    come.end(none);
}

/// Asks for all rows of both views at once, into the second cache: 8% faster than without. (Into the first one, or only every second
/// line of a row: half of that.)
#[inline(always)]
pub fn fetch(r: &Rel, c: &Changes) {
    #[cfg(target_arch = "x86_64")]
    for list in [&c.come, &c.go] {
        for i in 0..list.n {
            for v in 0..2 {
                let row = r.rows().as_ptr().wrapping_add(list.row[v][i] as usize) as *const i8;
                for line in 0..RELW / 64 {
                    use core::arch::x86_64::*;
                    // SAFETY: an address inside the row.
                    unsafe { _mm_prefetch::<_MM_HINT_T1>(row.wrapping_add(64 * line)) };
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (r, c);
}

/// Writes the sums of `from`, with the rows that go and come for view v, to both places. The rows are stored 128 higher than they
/// are worth, and as every row that comes has one that goes beside it (an empty one if need be), the 128 cancel out.
#[cfg_attr(feature = "prof", inline(never))]
pub unsafe fn add(r: &Rel, from: *const Sum, to: [*mut Sum; 2], c: &mut Changes, v: usize) {
    let n = c.come.n.max(c.go.n);
    for list in [&mut c.come, &mut c.go] {
        if list.full < n {
            list.row[v][list.n..n].fill(r.rows().len() as u32 - 1);
        }
    }
    add_rows(from as *const i16, &to[..if to[0] == to[1] { 1 } else { 2 }], r.rows(), &c.come.row[v][..n], &c.go.row[v][..n]);
}

/// Some sums at a time, so that they stay in registers until all rows are added. Interleaving brings each pair of weights side by
/// side, within the 128-bit halves of a register; the sums are kept in the order that this gives (`nnue::in_sums`).
#[cfg(all(target_feature = "avx2", not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))))]
#[inline(always)]
unsafe fn add_rows(from: *const i16, to: &[*mut Sum], rows: &[Row], come: &[u32], go: &[u32]) {
    use core::arch::x86_64::*;
    const PART: usize = if RELW < 128 { RELW } else { 128 };
    const REGS: usize = PART / 16;
    let signs = _mm256_set1_epi16(0xFF01u16 as i16);
    for at in (0..RELW).step_by(PART) {
        let mut s = [_mm256_setzero_si256(); REGS];
        for k in 0..REGS {
            s[k] = _mm256_load_si256(from.add(at + 16 * k) as *const _);
        }
        for (&x, &y) in come.iter().zip(go) {
            for k in 0..REGS / 2 {
                let get = |x: u32| _mm256_load_si256((rows.as_ptr().add(x as usize) as *const u8).add(at + 32 * k) as *const _);
                let (x, y) = (get(x), get(y));
                s[2 * k] = _mm256_add_epi16(s[2 * k], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(x, y), signs));
                s[2 * k + 1] = _mm256_add_epi16(s[2 * k + 1], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(x, y), signs));
            }
        }
        for &t in to {
            for k in 0..REGS {
                _mm256_store_si256((t as *mut i16).add(at + 16 * k) as *mut _, s[k]);
            }
        }
    }
}

#[cfg(not(all(target_feature = "avx2", not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni")))))]
#[inline(always)]
unsafe fn add_rows(from: *const i16, to: &[*mut Sum], rows: &[Row], come: &[u32], go: &[u32]) {
    use crate::nnue::in_sums;
    const PART: usize = 64;
    for at in (0..RELW).step_by(PART) {
        let mut s = *(from.add(at) as *const [i16; PART]);
        for (&x, &y) in come.iter().zip(go) {
            let (x, y) = (&rows[x as usize].0[at..at + PART], &rows[y as usize].0[at..at + PART]);
            for j in 0..PART {
                s[in_sums(j)] = s[in_sums(j)].wrapping_add(x[j] as i16 - y[j] as i16);
            }
        }
        for &t in to {
            *((t as *mut i16).add(at) as *mut [i16; PART]) = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folded::place;
    use crate::nnue::in_sums;
    use crate::rel::EMPTY;

    /// Every pair has the number that folded.rs gives it, in both views and for all ways round.
    #[test]
    fn pairs_have_their_numbers() {
        let mut n = 0;
        for (looker, from, d, to) in (0..12 * 64 * 16 * 64usize).map(|i| (i / 65536 / 6 * 8 + i / 65536 % 6, i / 1024 % 64, i / 64 % 16, i % 64)) {
            let (c, kind) = (looker >> 3, looker & 7);
            let next = (to % 8).abs_diff(from % 8).max((to / 8).abs_diff(from / 8)) == 1;
            let can = match kind {
                KNIGHT => d >= 8,
                BISHOP => d < 8 && d % 4 > 1,
                ROOK => d < 8 && d % 4 < 2,
                QUEEN => d < 8,
                KING => d < 8 && next,
                _ => d < 8 && next && d % 4 > 1 && d / 4 == c,
            };
            if !can || !has(BEHIND.0[to][d], from) {
                continue;
            }
            for (target, ways) in (0..10 * 4).map(|i| (i / 4 / 5 * 8 + i / 4 % 5, i % 4)) {
                let flip = [7 * (ways & 1), 56 + 7 * (ways >> 1)];
                let want = [0, 1].map(|v| place(c ^ v, kind, from ^ flip[v], target >> 3 ^ v, target & 7, to ^ flip[v]) as u32);
                let got = pair(&TURN[ways], looker, from, target, to, d);
                assert_eq!([got as u32, (got >> 32) as u32], want, "{looker} on {from} looks at {target} on {to}");
                n += 1;
            }
        }
        // All looks on an empty board, at five kinds of men of two colours, seen in four ways: 3,864 of White's, and Black's.
        let pawns = 2 * 7 * 7;
        assert_eq!(n, (2 * (crate::rel::SQUARES - 2 * 2 * 7 * 7) + 2 * pawns) * 40);
    }

    /// Rows are added and taken away for any bytes, also such as no network has, and for sums that go round.
    #[test]
    fn rows_are_added() {
        if RELW == 0 {
            return;
        }
        let mut rng = Rng(3);
        let mut rows = vec![EMPTY; 50];
        for set in 0..200 {
            for x in rows.iter_mut().flat_map(|r| &mut r.0) {
                *x = if set % 2 == 0 { rng.below(256) as u8 } else { [0, 255, 128][rng.below(3)] };
            }
            let from = Box::new(Sum(std::array::from_fn(|_| rng.next() as i16)));
            let n = rng.below(40);
            let [come, go] = [0, 1].map(|_| (0..n).map(|_| rng.below(50) as u32).collect::<Vec<_>>());
            let mut to = [from.clone(), from.clone()];
            let places = to.each_mut().map(|x| &raw mut **x);
            // SAFETY: whole sums, and numbers of rows that exist.
            unsafe { add_rows(from.0.as_ptr(), &places[..1 + set / 2 % 2], &rows, &come, &go) };
            for j in 0..RELW {
                let k = in_sums(j);
                let want = from.0[k] as i32 + (0..n).map(|i| rows[come[i] as usize].0[j] as i32 - rows[go[i] as usize].0[j] as i32).sum::<i32>();
                assert_eq!(to[0].0[k], want as i16, "set {set}, neuron {j}, {n} rows");
                assert!(set / 2 % 2 == 0 || to[1].0[k] == want as i16);
            }
        }
    }
}
