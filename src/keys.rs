//! Three more ways to file what the search has learned about the evaluation's mistakes: by the files with passed pawns, by the pawns
//! before the kings, by the men that hang. The keys are our own; that corrections are kept in several tables with keys of their own is
//! common in strong engines since 2023. Switched off so far (cor_pass, cor_shield, cor_tens in params.rs).

use crate::attacks::{pawn_set_attacks, piece_attacks};
use crate::position::Position;
use crate::types::*;

fn beside(b: Bb) -> Bb {
    b | (b & !FILE_A) >> 1 | (b & !FILE_H) << 1
}

/// The files on which White (lower 8 bits) and Black have a passed pawn: no enemy pawn ahead of it on its own file and the two beside it.
pub fn passed(p: &Position) -> usize {
    let [w, b] = [0, 1].map(|c: usize| p.types[PAWN] & p.colors[c]);
    let down = |x: Bb| {
        let x = x >> 8 | x >> 16;
        let x = x | x >> 16;
        x | x >> 32
    };
    let up = |x: Bb| {
        let x = x << 8 | x << 16;
        let x = x | x << 16;
        x | x << 32
    };
    let files = |x: Bb| {
        let x = x | x >> 32;
        let x = x | x >> 16;
        (x | x >> 8) as usize & 255
    };
    files(w & !beside(down(b))) | files(b & !beside(up(w))) << 8
}

/// Own pawns on the two ranks before each king, on his file and the two beside it (0 to 6 each), and who still has a queen: below 196.
pub fn shield(p: &Position) -> usize {
    let before = |c: usize| {
        let row = beside(p.types[KING] & p.colors[c]);
        let zone = if c == WHITE { row << 8 | row << 16 } else { row >> 8 | row >> 16 };
        (zone & p.types[PAWN] & p.colors[c]).count_ones() as usize
    };
    let queen = |c: usize| (p.types[QUEEN] & p.colors[c] != 0) as usize;
    (before(0) * 7 + before(1)) * 4 + queen(0) * 2 + queen(1)
}

/// What side `c` attacks with pawns; with minor pieces or less; with rooks or less; with anything.
fn reach(p: &Position, c: usize) -> [Bb; 4] {
    let occ = p.occ();
    let mut a = [pawn_set_attacks(c, p.types[PAWN] & p.colors[c]); 4];
    for pt in [KNIGHT, BISHOP, ROOK, QUEEN, KING] {
        let mut men = p.types[pt] & p.colors[c];
        while men != 0 {
            let hit = piece_attacks(pt, pop(&mut men), occ);
            for (i, x) in a.iter_mut().enumerate().skip(1) {
                if i == 3 || i == 2 && pt <= ROOK || pt <= BISHOP {
                    *x |= hit;
                }
            }
        }
    }
    a
}

/// For each side the dearest man that hangs (nothing, pawn, minor piece, rook, queen) and how many do (0, 1, 2 or more). A man hangs if it is attacked and either
/// nobody protects it or a cheaper man attacks it. Below 256.
pub fn tension(p: &Position) -> usize {
    let a = [reach(p, 0), reach(p, 1)];
    let of = |c: usize| {
        let [by_pawn, by_minor, by_rook, all] = a[c ^ 1];
        let loose = all & !a[c][3];
        let men = |t: usize| p.types[t] & p.colors[c];
        let hang = [men(PAWN) & loose, (men(KNIGHT) | men(BISHOP)) & (loose | by_pawn), men(ROOK) & (loose | by_minor), men(QUEEN) & (loose | by_rook)];
        let many = hang.iter().map(|h| h.count_ones() as usize).sum::<usize>().min(2);
        hang.iter().rposition(|h| *h != 0).map_or(0, |i| i + 1) * 3 + many
    };
    of(0) * 16 + of(1)
}
