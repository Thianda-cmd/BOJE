//! The aggressive style. It bends the evaluation in favour of one side only, the
//! side BOJE plays: pressure on the enemy king, open lines and pawn storms
//! towards it, pieces kept on the board, and draws worth less than nothing. Were
//! the bonus given to both sides, BOJE would mostly become afraid for its own
//! king. All weights default to zero, which is the normal BOJE. (A bonus for one's
//! own side is an old idea: contempt, or optimism in Stockfish. The terms are ours.)

use crate::attacks::*;
use crate::position::Position;
use crate::types::*;

/// Named settings for the UCI option `Style`.
pub const AGGRESSIVE: &[(&str, i32)] = &[("agg_king", 150), ("agg_keep", 100), ("agg_sac", 100), ("agg_draw", 60)];

/// How dangerous are the pieces of `c` for the other king? Roughly 0 to 300 on
/// the evaluation's scale.
pub fn pressure(p: &Position, c: usize) -> i32 {
    let tb = t();
    let occ = p.occ();
    let own = p.colors[c];
    let k = p.king_sq(c ^ 1);
    let ring = tb.king(k) | bit(k);
    // The squares in front of their king, seen from their side.
    let zone = if c == WHITE { ring | ring >> 8 } else { ring | ring << 8 };
    let (mut units, mut men) = (0, 0);
    let mut b = own & !(p.types[PAWN] | p.types[KING]);
    while b != 0 {
        let s = pop(&mut b);
        let pt = (p.board[s] & 7) as usize;
        let hits = (piece_attacks(pt, s, occ) & zone).count_ones() as i32;
        if hits > 0 {
            men += 1;
            units += [0, 7, 6, 8, 11, 0][pt] + 2 * hits.min(4);
        }
    }
    // Two attackers are more than twice as dangerous as one, and so on.
    let mut v = units * [0, 1, 3, 5, 7, 8, 8, 8][men.min(7) as usize] / 4;
    let f = k & 7;
    for g in f.saturating_sub(1)..=(f + 1).min(7) {
        let file = FILE_A << g;
        if file & p.of(c ^ 1, PAWN) == 0 {
            v += 9;
        }
        // Storming pawns: the further, the better.
        let mut q = file & p.of(c, PAWN);
        while q != 0 {
            let r = (pop(&mut q) ^ (c * 56)) >> 3;
            v += [0, 0, 0, 4, 10, 16, 8, 0][r];
        }
    }
    v
}

/// Bonus for the side `c` that BOJE plays, from that side's point of view.
#[inline(never)]
pub fn bonus(p: &Position, c: usize, king: i32, keep: i32, sac: i32) -> i32 {
    let a = pressure(p, c);
    // A concentrated attack is worth more than its parts.
    let mut v = a * (100 + a.min(150)) / 160 * king / 100;
    if sac > 0 && a > 20 {
        // Compensation: material given up hurts less while the attack rolls. In
        // pawns, for our side; at most a rook and a pawn are forgiven in part.
        let m = |x: usize| {
            let n = |pt: usize| p.of(x, pt).count_ones() as i32;
            n(PAWN) + 3 * (n(KNIGHT) + n(BISHOP)) + 5 * n(ROOK) + 9 * n(QUEEN)
        };
        let down = (m(c ^ 1) - m(c)).clamp(0, 6);
        v += down * 90 * (a - 20).min(100) / 100 * sac / 100;
    }
    if keep > 0 {
        let n = |b: Bb| b.count_ones() as i32;
        let men = n(p.types[KNIGHT] | p.types[BISHOP]) * 5 + n(p.types[ROOK]) * 7 + n(p.of(c, QUEEN)) * 45;
        v += (men - 60) * keep / 100;
    }
    v
}
