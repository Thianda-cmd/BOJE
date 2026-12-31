//! The relations' part of the sums, kept from position to position. Every ply of the search remembers for which position its part
//! is. Whichever of the last few is most like a new position, a position before it or a sister, is where the new one's part starts
//! from: only the rows that go and come between the two are added (rel.rs has the slow control, which adds all of them anew).
//!
//! Who has to be found is said by one of two finders with the same tasks: wide.rs with AVX-512, look.rs on any other processor.

use crate::facts;
use crate::position::Position;
use crate::rel::{Rel, RELW};
use crate::types::*;

#[cfg(not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni", target_feature = "avx512vbmi2", target_feature = "avx512vpopcntdq", target_feature = "avx512vl", target_feature = "gfni", target_feature = "bmi2")))]
pub use crate::look as finder;
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni", target_feature = "avx512vbmi2", target_feature = "avx512vpopcntdq", target_feature = "avx512vl", target_feature = "gfni", target_feature = "bmi2"))]
pub use crate::wide as finder;
use finder::{Changes, Men, Sets};

/// What relations add to the last sums of a view.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Sum(pub [i16; RELW]);

/// White's and Black's pawns. On the first and the last rank, where no pawn stands, is written which way round both sides see the
/// board, in Black's number the opposite of White's: so another way round looks far away, and a number of nothing but ones is no
/// position.
pub type Pawns = [Bb; 2];
pub const EDGES: Bb = RANK_1 | RANK_8;
const NOTHING: Pawns = [!0; 2];

#[inline(always)]
pub fn pawns_of(p: &Position, flip: [u8; 2]) -> Pawns {
    let mark = (flip[0] as Bb & 1) * RANK_1 | (flip[1] as Bb & 1) * RANK_8;
    [p.colors[WHITE] & p.types[PAWN] | mark, p.colors[BLACK] & p.types[PAWN] | mark ^ EDGES]
}

/// Did both sides see the board the same way round?
#[inline(always)]
pub fn same_way(a: &Pawns, b: &Pawns) -> bool {
    ((a[0] ^ b[0]) | (a[1] ^ b[1])) & EDGES == 0
}

/// More rows than can go or come at once: 32 men look at 8 others at most, 16 pawns make at most 120 pairs, and the finders write
/// up to 32 numbers at a time.
pub const MOST: usize = 416;

/// Numbers of rows (T has 16 or 32 bits) for both views, in the same order. Up to place `full` there are empty rows behind them.
pub struct Rows<T> {
    pub row: [[T; MOST]; 2],
    pub n: usize,
    pub full: usize,
}

/// The rows that lie between two positions.
pub struct Change<T> {
    pub go: Rows<T>,
    pub come: Rows<T>,
}

impl<T: Copy + Default> Default for Change<T> {
    fn default() -> Change<T> {
        let none = || Rows { row: [[T::default(); MOST]; 2], n: 0, full: 0 };
        Change { go: none(), come: none() }
    }
}

/// So many plies are compared with a new position: from five before it to two behind it.
const NEAR: usize = 8;
const BEFORE: usize = 5;

/// What a search thread keeps about the relations.
pub struct Kept {
    /// For every ply: the sums of both views, and the position that they are of.
    sums: Vec<[Sum; 2]>,
    sets: Vec<Sets>,
    men: Vec<Men>,
    pawns: Vec<Pawns>,
    /// The last ones for each side and each way round, whatever the ply.
    homes: Vec<(Sum, Sets, Men, Pawns)>,
    /// What `find` has found, and from which ply's sums it counts. None: there is nothing left to add.
    change: Box<Changes>,
    start: Option<usize>,
}

impl Default for Kept {
    fn default() -> Kept {
        let plies = if RELW > 0 { MAX_PLY + 8 + NEAR } else { 0 };
        Kept {
            sums: vec![[Sum([0; RELW]); 2]; plies],
            sets: vec![Sets::EMPTY; plies],
            men: vec![Men::EMPTY; plies],
            pawns: vec![NOTHING; plies],
            homes: vec![(Sum([0; RELW]), Sets::EMPTY, Men::EMPTY, [0; 2]); 4],
            change: Box::default(),
            start: None,
        }
    }
}

impl Kept {
    /// Forgets all sums, and with them the positions that they are of: at every new game and every change of the network.
    pub fn forget(&mut self) {
        self.pawns.fill(NOTHING);
        self.homes.fill((Sum([0; RELW]), Sets::EMPTY, Men::EMPTY, [0; 2]));
        self.start = None;
    }

    /// Finds the rows that go and come up to this position at this ply and asks for them, so that they are on their way when `add`
    /// needs them. `hits`: the squares that each of twelve kinds of men attacks; only contacts need them. `flip`: what turns a square
    /// into the view of each side.
    #[cfg_attr(feature = "prof", inline(never))]
    #[cfg_attr(not(feature = "prof"), inline(always))]
    pub fn find(&mut self, r: &Rel, p: &Position, hits: &facts::Sets, flip: [u8; 2], ply: usize) {
        let new = finder::Picture::new(r, p, hits, flip);
        let low = ply.saturating_sub(BEFORE);
        self.start = finder::nearest(r, &new, &self.sets[low..low + NEAR], &self.pawns[low..low + NEAR]).map(|k| low + k);
        if let Some(k) = self.start {
            finder::changes(r, (&self.sets[k], &self.men[k], self.pawns[k]), &new, flip, &mut self.change);
            finder::fetch(r, &self.change);
        } else {
            // One of the kings has crossed the middle: each view starts from the last position that it has seen this way round.
            for v in 0..2 {
                let (sum, sets, men, pawns) = &mut self.homes[v * 2 + (flip[v] & 7 != 0) as usize];
                finder::changes(r, (sets, men, *pawns), &new, flip, &mut self.change);
                let sum = sum as *mut Sum;
                // SAFETY: whole sums; if two of them are the same one, every part is read before it is written.
                unsafe { finder::add(r, sum, [sum, &mut self.sums[ply][v]], &mut self.change, v) };
                new.keep(sets, men, pawns);
            }
        }
        new.keep(&mut self.sets[ply], &mut self.men[ply], &mut self.pawns[ply]);
    }

    /// The sums of a ply that is up to date.
    #[inline(always)]
    pub fn at(&self, ply: usize) -> &[Sum; 2] {
        &self.sums[ply]
    }

    /// Adds what `find` has found: the sums of this ply.
    #[inline(always)]
    pub fn add(&mut self, r: &Rel, ply: usize) -> &[Sum; 2] {
        if let Some(k) = self.start.take() {
            for v in 0..2 {
                let sums = self.sums.as_mut_ptr() as *mut [Sum; 2];
                // SAFETY: both plies are inside the list; else as above.
                unsafe {
                    let to = &raw mut (*sums.add(ply))[v];
                    finder::add(r, &raw const (*sums.add(k))[v], [to, to], &mut self.change, v);
                }
            }
        }
        &self.sums[ply]
    }
}
