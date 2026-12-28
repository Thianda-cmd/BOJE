//! The incremental SIMD evaluation against a plain implementation written from
//! docs/FORMATS.md (format 2), on random networks and random games. In builds for a
//! network of format 3 there is nothing to test here.

use boje_core::nnue::{self, NnState, KING_BUCKETS, L1, OUT_BUCKETS};
use boje_core::position::Position;
use boje_core::types::*;

struct Plain {
    w: Vec<i16>,
    b: Vec<i16>,
    ow: Vec<i16>,
    ob: Vec<i32>,
    map: [u8; 64],
}

fn random_net(rng: &mut Rng) -> (Plain, Vec<u8>) {
    let mut r = |lim: i32| (rng.below(2 * lim as usize + 1) as i32 - lim) as i16;
    let w: Vec<i16> = (0..KING_BUCKETS * 768 * L1).map(|_| r(240)).collect();
    let b: Vec<i16> = (0..L1).map(|_| r(800)).collect();
    let ow: Vec<i16> = (0..OUT_BUCKETS * 2 * L1).map(|_| r(600)).collect(); // keeps |out| < 64, as the spec demands
    let ob: Vec<i32> = (0..OUT_BUCKETS).map(|_| r(9000) as i32 * 3000).collect();
    let mut map = [0u8; 64];
    for (i, m) in map.iter_mut().enumerate() {
        *m = ((i * 7) % KING_BUCKETS) as u8;
    }
    let mut f = Vec::new();
    f.extend_from_slice(b"BOJENET2");
    for v in [L1 as u32, KING_BUCKETS as u32, OUT_BUCKETS as u32, 1, 1020, 1024, 400] {
        f.extend_from_slice(&v.to_le_bytes());
    }
    f.extend_from_slice(&map);
    f.resize(128, 0);
    for x in w.iter().chain(&b).chain(&ow) {
        f.extend_from_slice(&x.to_le_bytes());
    }
    for x in &ob {
        f.extend_from_slice(&x.to_le_bytes());
    }
    (Plain { w, b, ow, ob, map }, f)
}

fn plain_eval(n: &Plain, p: &Position) -> i32 {
    let mut acc = [vec![0i32; L1], vec![0i32; L1]];
    for persp in 0..2 {
        let mut k = p.king_sq(persp);
        if persp == 1 {
            k ^= 56;
        }
        let mirror = if k & 7 >= 4 { 7 } else { 0 };
        let bucket = n.map[k ^ mirror] as usize;
        for j in 0..L1 {
            acc[persp][j] = n.b[j] as i32;
        }
        for sq in 0..64 {
            let pc = p.board[sq];
            if pc == NO_PIECE {
                continue;
            }
            let s = if persp == 1 { sq ^ 56 } else { sq } ^ mirror;
            let enemy = (pc >> 3) as usize != persp;
            let f = bucket * 768 + if enemy { 384 } else { 0 } + (pc & 7) as usize * 64 + s;
            for j in 0..L1 {
                acc[persp][j] += n.w[f * L1 + j] as i32;
            }
        }
    }
    let us = p.stm as usize;
    let b = ((p.occ().count_ones() as usize - 2) / 4).min(7);
    let mut s = 0i64;
    for (half, a) in [&acc[us], &acc[us ^ 1]].into_iter().enumerate() {
        for j in 0..L1 {
            let v = a[j].div_euclid(4).clamp(0, 255) as i64;
            s += (v * v / 2) * n.ow[b * 2 * L1 + half * L1 + j] as i64;
        }
    }
    ((s + n.ob[b] as i64) / 83232) as i32
}

#[test]
fn simd_matches_plain() {
    if nnue::L2 > 0 {
        return; // see nnue3.rs
    }
    boje_core::attacks::init();
    let mut rng = Rng(7);
    let (plain, file) = random_net(&mut rng);
    nnue::set_default(nnue::load_bytes(&file).unwrap());
    let mut nn = NnState::new();
    let (mut checked, mut kings) = (0, 0);
    for game in 0..60 {
        let mut p = if game % 3 == 0 {
            Position::from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1").unwrap()
        } else {
            Position::start()
        };
        nn.reset(&p);
        let mut line = vec![p];
        for _ in 0..150 {
            let l = p.legal_moves();
            if l.n == 0 || rng.below(9) == 0 && line.len() > 1 {
                // Step back, as the search does after a move is refuted.
                line.pop();
                nn.pop();
                p = *line.last().unwrap();
                if l.n == 0 {
                    break;
                }
                continue;
            }
            let m = l.as_slice()[rng.below(l.n)];
            kings += (p.board[m.from()] & 7 == 5) as i32;
            nn.push(&p, m);
            p.make(m);
            line.push(p);
            // Leave gaps, so that several pending updates are applied at once.
            // Some games leave gaps of more than eight moves.
            if if game % 4 == 1 { rng.below(14) == 0 } else { rng.below(3) != 0 } {
                assert_eq!(nn.evaluate(&p), plain_eval(&plain, &p), "{}", p.fen());
                checked += 1;
            }
        }
    }
    assert!(checked > 3000 && kings > 300, "{checked} {kings}");
}
