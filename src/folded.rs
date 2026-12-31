//! True pairs, for example "the knight on c3 looks at the pawn on e4" (`rel::PAIRS`): where their rows lie in memory, and which of
//! them are one row there.
//!
//! Along each of the eight lines a man is looked at by the nearest man there at most, and from each of the eight knight's jumps by
//! one man at most. So the finders (pairs.rs with AVX-512, look.rs without) look for pairs direction by direction, and the number of
//! a row is made of the looker's square and the direction, for long-range men of the line and the target's place on it. All these
//! parts turn with the board by an exclusive or.
//!
//! Pairs that always hold together are looked for only once, and their rows are added up when the network is loaded:
//! * A pawn looks at a pawn of its own side: the two are a pawn pair as well (`rel::PPAIR`), so that row has both.
//! * Rooks and queens on a line, bishops and queens on a diagonal, two knights, pawns of two sides: both look at each other. Both
//!   places have the sum, and one of the two directions is looked for.
//! * A pawn looks at a bishop or a queen: that one looks back, and is looked for.
//!
//! No row gets more than two parts, so weights up to 63 stay below 127. (Found here by counting which pairs never come alone. Stockfish
//! leaves such pairs out of its inputs from the beginning, as far as the AI that wrote this remembers.)
use crate::attacks::{pawn_set_attacks, piece_attacks};
use crate::rel::{Row, EMPTY};
use crate::types::*;

/// Aligned like a line of memory.
#[repr(C, align(64))]
pub struct Table<T>(pub T);

/// Rows of a block. There is a block for each colour of the looker and of the target, kind of target and group of lookers; in it 32
/// rows for each square of the looker.
pub const BLOCK: usize = 2048;
/// Rows of pairs. Behind them are those of the pawn pairs and an empty one.
pub const ROWS: usize = 60 * BLOCK;
pub const PAWN_PAIRS: usize = 2304;

/// Rooks and bishops, queens, the others.
const fn group(kind: usize) -> usize {
    match kind {
        ROOK | BISHOP => 0,
        QUEEN => 1,
        _ => 2,
    }
}

/// The number of the direction from one square to another: 0 to 7 for lines, +8, -8, +1, -1, +9, -9, +7, -7, and 8 to 15 for jumps,
/// +17, -17, +15, -15, +10, -10, +6, -6.
pub fn direction(from: usize, to: usize) -> usize {
    let (x, y) = ((to % 8) as i32 - (from % 8) as i32, (to / 8) as i32 - (from / 8) as i32);
    let jump = [(1, 2), (-1, -2), (-1, 2), (1, -2), (2, 1), (-2, -1), (-2, 1), (2, -1)].iter().position(|&j| j == (x, y));
    let line = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (-1, 1), (1, -1)].iter().position(|&d| d == (x.signum(), y.signum()));
    jump.map_or(line.unwrap_or(0), |j| 8 + j)
}

/// The row of a pair as one side sees it: colours are own (0) and foe (1).
pub fn place(c: usize, kind: usize, from: usize, d: usize, target: usize, to: usize) -> usize {
    let e = direction(from, to);
    let sub = match kind {
        KNIGHT => e - 8,
        KING => 8 + e,
        PAWN => 16 + e,
        _ => e / 2 * 8 + if e < 2 { to / 8 } else { to % 8 },
    };
    ((c * 2 + d) * 15 + target * 3 + group(kind)) * BLOCK + from * 32 + sub
}

// ---- The parts of these numbers for the finders, by "code": directions of long-range men 0 to 7, jumps 8 to 15, directions of
// kings 16 to 23, of pawns 24 to 31. (All twice, for the instruction that looks up 64 bytes.)

/// The last five bits of a row's number, without the target's place on the line.
const fn begins() -> [u8; 64] {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        let (e, k) = (i % 8, i % 32 / 8);
        t[i] = match k {
            0 => e / 2 * 8,
            1 => e,
            2 => 8 + e,
            _ => 16 + e,
        } as u8;
        i += 1;
    }
    t
}
pub static BEGIN: Table<[u8; 64]> = Table(begins());

/// The target's place counts only for long-range men.
const fn places() -> [u8; 64] {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        if i % 32 < 8 {
            t[i] = 7;
        }
        i += 1;
    }
    t
}
pub static PLACE: Table<[u8; 64]> = Table(places());

/// What a view turns in the last five bits, for each way round (`way`).
const fn turned(files: bool, ranks: bool) -> [u8; 64] {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        let (e, k) = (i % 8, i % 32 / 8);
        let both = if ranks { 3 } else { 0 } ^ if files { 2 } else { 0 };
        t[i] = if k == 1 {
            both
        } else if k > 1 {
            if e < 2 { ranks as u8 } else if e < 4 { files as u8 } else { both }
        } else if e < 2 {
            ranks as u8 * 7
        } else {
            files as u8 * 7 ^ if e >= 4 && files != ranks { 8 } else { 0 }
        };
        i += 1;
    }
    t
}
pub static TURNED: Table<[[u8; 64]; 4]> = Table([turned(false, false), turned(true, false), turned(false, true), turned(true, true)]);

/// Number of a way round: 0, 1, 2, 3 for a view that turns squares by 0, 7, 56, 63.
#[inline(always)]
pub const fn way(flip: u8) -> usize {
    (flip & 1 | flip >> 4 & 2) as usize
}

/// By piece code: what a looker adds to the code of the direction; what looker and target add to the number of the block, for the
/// view of each side.
const fn by_piece(what: usize, v: usize) -> [u8; 16] {
    let mut t = [0; 16];
    let mut pc = 0;
    while pc < 16 {
        let (c, k) = (pc >> 3 ^ v, pc & 7);
        if k < 6 {
            t[pc] = match what {
                0 => if k == KING { 16 } else if k == PAWN { 24 } else { 0 },
                1 => c * 30 + group(k),
                _ => c * 15 + k * 3,
            } as u8;
        }
        pc += 1;
    }
    t
}
pub static CODE: Table<[u8; 16]> = Table(by_piece(0, 0));
pub static LOOKER: Table<[[u8; 16]; 2]> = Table([by_piece(1, 0), by_piece(1, 1)]);
pub static TARGET: Table<[[u8; 16]; 2]> = Table([by_piece(2, 0), by_piece(2, 1)]);

/// Room for so many rows of zeros; memory that is never used is never taken.
fn zeros(n: usize) -> Vec<Row> {
    assert!(std::mem::size_of::<Row>() > 0);
    // SAFETY: a row is plain bytes, and the vector gets what it would have asked for itself.
    unsafe {
        let l = std::alloc::Layout::array::<Row>(n).unwrap();
        let p = std::alloc::alloc_zeroed(l) as *mut Row;
        if p.is_null() {
            std::alloc::handle_alloc_error(l);
        }
        Vec::from_raw_parts(p, n, n)
    }
}

/// The rows in the order of `place`, behind them those of the pawn pairs and an empty one; made once from the rows of the file.
/// `number`: which one is that of a pair as one side sees it (colour, kind and square of the looker, then of the target); `pawns`:
/// the first row of the pawn pairs, if the file has any; `partner`: the row for two pawns by their numbers among 96.
pub fn rows(file: &[Row], number: &dyn Fn(usize, usize, usize, usize, usize, usize) -> usize, pawns: Option<usize>, partner: &[[u16; 96]]) -> Vec<Row> {
    let mut to = zeros(ROWS + PAWN_PAIRS + 1);
    to[ROWS..].fill(EMPTY);
    if let Some(first) = pawns {
        to[ROWS..ROWS + PAWN_PAIRS].copy_from_slice(&file[first..first + PAWN_PAIRS]);
    }
    let mut used = vec![false; ROWS];
    for i in 0..4 * 5 * 6 * 64 {
        let (c, d, target, kind, from) = (i / 3840, i / 1920 % 2, i / 384 % 5, i / 64 % 6, i % 64);
        if kind == PAWN && !(8..56).contains(&from) {
            continue;
        }
        let mut x = if kind == PAWN { pawn_set_attacks(c, bit(from)) } else { piece_attacks(kind, from, 0) };
        while x != 0 {
            let t = pop(&mut x);
            if target == PAWN && !(8..56).contains(&t) {
                continue;
            }
            let line = |k: usize| k == QUEEN || k == if direction(from, t) < 4 { ROOK } else { BISHOP };
            // The place of the same two men with the parts exchanged: only if the other one can look back.
            let (here, back) = (place(c, kind, from, d, target, t), || Some(place(d, target, t, c, kind, from)));
            let long = |k: usize| k == ROOK || k == BISHOP || k == QUEEN;
            let places = match (kind, target) {
                (PAWN, PAWN) if c == d => [Some(ROWS + partner[c * 48 + from - 8][d * 48 + t - 8] as usize), None],
                (PAWN, BISHOP | QUEEN) => [back(), None],
                // Both rows at both places: whichever of the two is looked for finds the sum.
                (PAWN, PAWN) | (KNIGHT, KNIGHT) => [Some(here), back()],
                _ if long(kind) && long(target) && line(target) => [Some(here), back()],
                _ => [Some(here), None],
            };
            for p in places.into_iter().flatten() {
                if p < ROWS && !std::mem::replace(&mut used[p], true) {
                    to[p] = EMPTY;
                }
                // Both are 128 higher than their weights, and so is the sum.
                let part = &file[number(c, kind, from, d, target, t)].0;
                to[p].0.iter_mut().zip(part).for_each(|(a, &b)| *a = a.wrapping_add(b).wrapping_sub(128));
            }
        }
    }
    to
}
