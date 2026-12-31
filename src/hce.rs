//! Hand-written evaluation. It exists to bootstrap: it plays the very first
//! self-play games, from which the first network learns. The numbers are round
//! guesses of the AI that wrote them.

use crate::attacks::*;
use crate::position::Position;
use crate::rel::RELW;
use crate::types::*;

const MAT: [(i32, i32); 6] = [(85, 115), (330, 320), (345, 345), (480, 570), (1000, 1040), (0, 0)];
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];

const fn axis(x: usize) -> usize {
    if x < 4 {
        3 - x
    } else {
        x - 4
    }
}

/// Piece-square bonus for a white piece, from simple geometry.
const fn psq(pt: usize, sq: usize) -> (i32, i32) {
    let (f, r) = (sq & 7, sq >> 3);
    let (fd, rd) = (axis(f), axis(r));
    let ring = if fd > rd { fd } else { rd };
    match pt {
        PAWN => {
            let mg = [0, 0, 2, 8, 16, 30, 60, 0][r];
            let eg = [0, 0, 4, 12, 28, 55, 95, 0][r];
            let c = if fd == 0 {
                [0, -12, 10, 18, 8, 0, 0, 0][r]
            } else if fd == 1 {
                [0, 0, 2, 6, 4, 0, 0, 0][r]
            } else {
                0
            };
            (mg + c, eg)
        }
        KNIGHT => ([20, 8, -8, -28][ring] + 2 * (r as i32 - 3), [14, 6, -8, -26][ring]),
        BISHOP => ([10, 8, 2, -10][ring], [8, 4, 0, -8][ring]),
        ROOK => {
            let seventh = if r == 6 { 15 } else { 0 };
            (seventh + [6, 4, 0, -2][fd], seventh + r as i32)
        }
        QUEEN => ([4, 4, 0, -6][ring], [22, 14, 0, -16][ring]),
        _ => (
            [0, -18, -45, -70, -90, -100, -100, -100][r] + [-14, 6, 28, 20][fd],
            [30, 16, -6, -32][ring],
        ),
    }
}

const fn build() -> [[(i32, i32); 64]; 6] {
    let mut t = [[(0, 0); 64]; 6];
    let mut p = 0;
    while p < 6 {
        let mut s = 0;
        while s < 64 {
            let (a, b) = psq(p, s);
            t[p][s] = (a + MAT[p].0, b + MAT[p].1);
            s += 1;
        }
        p += 1;
    }
    t
}
static PSQ: [[(i32, i32); 64]; 6] = build();

const PASSED: [(i32, i32); 8] =
    [(0, 0), (0, 12), (4, 20), (12, 40), (30, 70), (60, 120), (100, 190), (0, 0)];

/// Score from the side to move's point of view, on the engine's scale where
/// sigmoid(score / 400) is roughly the expected result.
pub fn evaluate(p: &Position) -> i32 {
    let tb = t();
    let occ = p.occ();
    let (mut mg, mut eg, mut phase) = (0, 0, 0);
    for c in 0..2 {
        let sign = if c == WHITE { 1 } else { -1 };
        let flip = c * 56;
        let own = p.colors[c];
        let opp = p.colors[c ^ 1];
        let pawns = p.of(c, PAWN);
        let their_pawns = p.of(c ^ 1, PAWN);
        let pawn_att = pawn_set_attacks(c, pawns);
        let their_pawn_att = pawn_set_attacks(c ^ 1, their_pawns);
        let k = p.king_sq(c);
        let ok = p.king_sq(c ^ 1);
        let zone = tb.king(ok) | bit(ok);
        let safe = !own & !their_pawn_att;
        let (mut m, mut e) = (0, 0);
        let (mut units, mut attackers) = (0, 0);

        let mut b = own;
        while b != 0 {
            let s = pop(&mut b);
            let pt = (p.board[s] & 7) as usize;
            let (a, z) = PSQ[pt][s ^ flip];
            m += a;
            e += z;
            phase += PHASE[pt];
            let att = match pt {
                PAWN => {
                    let file = FILE_A << (s & 7);
                    let near = file | (file & !FILE_A) >> 1 | (file & !FILE_H) << 1;
                    let ahead = if c == WHITE { !0u64 << 8 << (s & !7) } else { !(!0u64 << (s & !7)) };
                    let r = (s ^ flip) >> 3;
                    if near & ahead & their_pawns == 0 && file & ahead & pawns == 0 {
                        m += PASSED[r].0;
                        e += PASSED[r].1;
                        // A passer is worth more when our king is closer.
                        let d = |x: usize| ((x & 7).abs_diff(s & 7)).max((x >> 3).abs_diff(s >> 3)) as i32;
                        e += (d(ok) - d(k)) * 4 * r as i32 / 2;
                    }
                    if near & !file & pawns == 0 {
                        m -= 10;
                        e -= 12;
                    }
                    if file & ahead & pawns != 0 {
                        m -= 8;
                        e -= 18;
                    }
                    if has(pawn_att, s) {
                        m += 8;
                        e += 6;
                    }
                    continue;
                }
                KING => continue,
                _ => piece_attacks(pt, s, occ),
            };
            let mob = (att & safe).count_ones() as i32;
            match pt {
                KNIGHT => {
                    m += 4 * (mob - 4);
                    e += 4 * (mob - 4);
                }
                BISHOP => {
                    m += 4 * (mob - 6);
                    e += 5 * (mob - 6);
                }
                ROOK => {
                    m += 2 * (mob - 7);
                    e += 4 * (mob - 7);
                    let file = FILE_A << (s & 7);
                    if file & pawns == 0 {
                        let open = file & their_pawns == 0;
                        m += if open { 26 } else { 12 };
                        e += if open { 12 } else { 8 };
                    }
                }
                _ => {
                    m += mob - 13;
                    e += 2 * (mob - 13);
                }
            }
            let hits = (att & zone).count_ones() as i32;
            if hits > 0 {
                attackers += 1;
                units += hits * [0, 3, 3, 4, 7, 0][pt];
            }
            if has(their_pawn_att, s) {
                m -= 45;
                e -= 35;
            }
        }
        if attackers >= 2 {
            m += (units * units / 8).min(400);
        }
        if (own & p.types[BISHOP]).count_ones() >= 2 {
            m += 28;
            e += 48;
        }
        // Pawn shield in front of a castled king.
        if (k ^ flip) >> 3 <= 1 {
            let front = if c == WHITE { tb.king(k) << 8 | tb.king(k) } else { tb.king(k) >> 8 | tb.king(k) };
            m += 12 * ((front & pawns).count_ones() as i32).min(3) - 24;
        }
        // Hanging pieces.
        let hang = pawn_att & opp & !their_pawns;
        m += 10 * hang.count_ones() as i32;
        mg += sign * m;
        eg += sign * e;
    }
    let ph = phase.min(24);
    let v = (mg * ph + eg * (24 - ph)) / 24;
    let v = if p.stm == 0 { v } else { -v } + 12;
    (v * 2).clamp(-20000, 20000)
}

/// A won position by rule is worth this much more than its details say, and no network
/// may say as much (6,000 has been seen for queen against pawn): otherwise taking the last
/// man would look like a loss.
pub const KNOWN: i32 = 10_000;
/// No evaluation is larger, if cheap looks are to be told from it (tt.rs). (The largest that a legal position can have is 17,474: nine
/// queens and all other men against a bare king.)
pub const MOST: i32 = 17_599;

/// One side has a bare king and the other enough pieces to mate.
/// Networks see such positions too rarely to learn the technique: push the king
/// to the edge (with bishop and knight into a corner of the bishop's colour) and
/// bring our own king closer. Score from the side to move's point of view.
#[cold]
pub fn lone_king(p: &Position) -> Option<i32> {
    let strong = if p.colors[WHITE].count_ones() == 1 { BLACK } else { WHITE };
    let n = |pt: usize| p.of(strong, pt).count_ones() as i32;
    // Two knights cannot force mate, whatever a network says (+900 has been seen).
    if n(KNIGHT) == 2 && p.occ().count_ones() == 4 {
        return Some(0);
    }
    let bishops = p.of(strong, BISHOP);
    const LIGHT: Bb = 0x55AA_55AA_55AA_55AA;
    let both_colours = bishops & LIGHT != 0 && bishops & !LIGHT != 0;
    let major = n(ROOK) + n(QUEEN) > 0;
    if !(major || both_colours || n(BISHOP) > 0 && n(KNIGHT) > 0) {
        return None;
    }
    let (k, s) = (p.king_sq(strong ^ 1), p.king_sq(strong));
    let gap = |a: usize, b: usize| ((a & 7).abs_diff(b & 7) + (a >> 3).abs_diff(b >> 3)) as i32;
    let edge = (axis(k & 7) + axis(k >> 3)) as i32;
    let mut v = KNOWN + 1700 + n(PAWN) * 100 + n(QUEEN) * 500 + n(ROOK) * 250 + (n(BISHOP) + n(KNIGHT)) * 120 + 25 * edge + 12 * (14 - gap(k, s));
    if !major && !both_colours {
        let corner = if bishops & LIGHT != 0 { gap(k, 7).min(gap(k, 56)) } else { gap(k, 0).min(gap(k, 63)) };
        v += 60 * (7 - corner);
    }
    let v = if RELW > 0 { v.min(MOST) } else { v };
    Some(if p.stm as usize == strong { v } else { -v })
}
