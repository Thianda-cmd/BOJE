//! Reads training games of other projects in the "binpack" format: chains of positions
//! that differ by one move. BOJE's network learned from games of Leela Chess Zero in this
//! format, see DATA.md. Written from the description of the format, docs/binpack.md of the
//! Stockfish tools. Every move is checked by BOJE's own rules, so a misread bit shows up at
//! once.
//!
//! A file is a row of blocks, "BINP" + u32 length (little-endian) + chains. A chain is a
//! 32-byte start (position, move, score, ply and result, halfmove clock, big-endian), a
//! u16 number of further plies, and a bit stream with a move and a change of the score for
//! each of them, padded to a whole byte.

use crate::attacks::*;
use crate::position::*;
use crate::types::*;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

/// Score of positions that the makers of the file want to be left out.
const SKIP: i16 = 32002;

pub struct Plan {
    /// The usable positions fall into so many random parts; keep part number `part`. With
    /// the same seed the parts have no position in common. One block in 256 (whole games)
    /// is in none of them: part number `one_in` is an eighth of those, for held-out tests.
    pub one_in: usize,
    pub part: usize,
    /// Leave out the first plies of a game: they repeat too often.
    pub from_ply: u16,
    /// Points of BOJE's scale per unit of log odds.
    pub scale: f64,
}

#[derive(Default)]
struct Count {
    all: AtomicU64,
    chains: AtomicU64,
    bad: AtomicU64,
    skipped: AtomicU64,
    tactical: AtomicU64,
    early: AtomicU64,
    late: AtomicU64,
    kept: AtomicU64,
    /// Results (0, 1, 2) by the size of the raw score.
    table: [[AtomicU64; 3]; 24],
}

const EDGES: [i32; 23] = [5, 10, 20, 30, 40, 60, 80, 100, 130, 160, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 5000, 10000, 20000];

/// The bit stream, highest bit first.
struct Bits<'a> {
    d: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn take(&mut self, n: u32) -> usize {
        let (i, s) = (self.at / 8, self.at % 8);
        let b = |k: usize| *self.d.get(k).unwrap_or(&0) as usize;
        self.at += n as usize;
        ((b(i) << 8 | b(i + 1)) >> (16 - s - n as usize)) & ((1 << n) - 1)
    }
    /// A choice among `n` things: as many bits as the largest index needs.
    fn choose(&mut self, n: usize) -> usize {
        self.take(if n < 2 { 0 } else { usize::BITS - (n - 1).leading_zeros() })
    }
    /// Groups of four bits, lowest first, each after a bit that says whether more follow.
    fn number(&mut self) -> u16 {
        let (mut v, mut shift) = (0usize, 0);
        loop {
            let g = self.take(5);
            v |= (g & 15) << shift;
            shift += 4;
            if g < 16 || shift > 16 {
                return v as u16;
            }
        }
    }
}

fn signed(u: u16) -> i16 {
    let r = u.rotate_right(1);
    (if r & 0x8000 != 0 { r ^ 0x7FFF } else { r }) as i16
}

fn nth(mut b: Bb, n: usize) -> Option<usize> {
    for _ in 0..n {
        b &= b.wrapping_sub(1);
    }
    if b == 0 { None } else { Some(b.trailing_zeros() as usize) }
}

/// Our move for a pair of squares, with the flags that BOJE wants.
fn complete(p: &Position, from: usize, to: usize, promo: usize) -> Option<Move> {
    let pc = p.board[from];
    if pc == NO_PIECE {
        return None;
    }
    let (pt, cap) = ((pc & 7) as usize, p.board[to] != NO_PIECE);
    let fl = if pt == PAWN && (to >= 56 || to < 8) {
        (if cap { flag::PROMO_CAP } else { flag::PROMO }) + promo as u16
    } else if pt == PAWN && to == p.ep as usize && from % 8 != to % 8 {
        flag::EP
    } else if cap {
        flag::CAPTURE
    } else if pt == PAWN && from.abs_diff(to) == 16 {
        flag::DOUBLE
    } else {
        flag::QUIET
    };
    Some(Move::new(from, to, fl))
}

fn castle(p: &Position, long: bool) -> Move {
    let k = p.king_sq(p.stm as usize);
    if long { Move::new(k, k.wrapping_sub(2) & 63, flag::CASTLE_Q) } else { Move::new(k, (k + 2) & 63, flag::CASTLE_K) }
}

/// The start of a chain: position, move, score, ply, result for the side to move.
fn start(b: &[u8]) -> Option<(Position, Move, i16, u16, i16)> {
    let word = |i: usize| u16::from_be_bytes([b[i], b[i + 1]]);
    let mut occ = u64::from_be_bytes(b[..8].try_into().unwrap());
    if occ.count_ones() > 32 {
        return None;
    }
    let (mut board, mut stm, mut rights, mut ep, mut i) = ([NO_PIECE; 64], 0, 0, NO_SQ, 0);
    while occ != 0 {
        let s = pop(&mut occ);
        let n = (b[8 + i / 2] >> (4 * (i % 2)) & 15) as usize;
        i += 1;
        board[s] = match n {
            0..=11 => make_piece(n & 1, n >> 1),
            // A pawn that has just made a double step and can be taken.
            12 => {
                let white = s / 8 == 3;
                ep = if white { s - 8 } else { s + 8 } as u8;
                make_piece(!white as usize, PAWN)
            }
            13 => {
                rights |= if s % 8 == 0 { 2 } else { 1 };
                make_piece(0, ROOK)
            }
            14 => {
                rights |= if s % 8 == 0 { 8 } else { 4 };
                make_piece(1, ROOK)
            }
            _ => {
                stm = 1;
                make_piece(1, KING)
            }
        };
    }
    let (pr, clock) = (word(28), word(30));
    let p = Position::from_parts(&board, stm, rights, ep, clock.min(255) as u8, pr & 0x3FFF)?;
    let m = word(24);
    let (kind, from, to) = (m >> 14, (m >> 8 & 63) as usize, (m >> 2 & 63) as usize);
    // Castling is written as the king taking his own rook.
    let mv = if kind == 2 { castle(&p, to < from) } else { complete(&p, from, to, (m & 3) as usize)? };
    Some((p, mv, signed(word(26)), pr & 0x3FFF, signed(pr >> 14)))
}

/// The next move of a chain: which of our men, then which of its squares.
fn next(p: &Position, b: &mut Bits) -> Option<Move> {
    let us = p.stm as usize;
    let (ours, theirs) = (p.colors[us], p.colors[us ^ 1]);
    let from = nth(ours, b.choose(ours.count_ones() as usize))?;
    let pt = (p.board[from] & 7) as usize;
    match pt {
        PAWN => {
            // Taking en passant only counts if it is legal.
            let ep = if p.ep != NO_SQ && p.legal_moves().as_slice().iter().any(|m| m.flag() == flag::EP) { bit(p.ep as usize) } else { 0 };
            let step = |s: usize| if us == 0 { s + 8 } else { s - 8 };
            let mut to = t().pawn[us][from] & (theirs | ep);
            let one = step(from);
            if p.board[one] == NO_PIECE {
                to |= bit(one);
                if from / 8 == [1, 6][us] && p.board[step(one)] == NO_PIECE {
                    to |= bit(step(one));
                }
            }
            let n = to.count_ones() as usize;
            if from / 8 == [6, 1][us] {
                let i = b.choose(4 * n);
                complete(p, from, nth(to, i / 4)?, i % 4)
            } else {
                complete(p, from, nth(to, b.choose(n))?, 0)
            }
        }
        KING => {
            let to = t().king[from] & !ours;
            let (long, short) = ([2, 8][us], [1, 4][us]);
            let n = to.count_ones() as usize;
            let i = b.choose(n + (p.castling & (long | short)).count_ones() as usize);
            if i < n { complete(p, from, nth(to, i)?, 0) } else { Some(castle(p, i == n && p.castling & long != 0)) }
        }
        _ => {
            let to = piece_attacks(pt, from, p.occ()) & !ours;
            complete(p, from, nth(to, b.choose(to.count_ones() as usize))?, 0)
        }
    }
}

/// Expected result (0 to 1) behind a raw score. Leela's converter writes
/// 660.6 q / (1 - 0.9751875 q^10) for a result q between -1 and 1; this undoes it.
pub fn chance(raw: i32) -> f64 {
    let (x, mut lo, mut hi) = (raw.abs() as f64, 0.0f64, 1.0f64);
    for _ in 0..40 {
        let q = (lo + hi) / 2.0;
        if 660.6 * q / (1.0 - 0.9751875 * q.powi(10)) < x { lo = q } else { hi = q }
    }
    0.5 + 0.5 * lo * (raw.signum() as f64)
}

fn block(d: &[u8], plan: &Plan, label: &[i16], rng: &mut Rng, out: &mut Vec<u8>, c: &Count) {
    let mut keep = |p: &Position, mv: Move, score: i16, ply: u16, result: i16| {
        c.all.fetch_add(1, Relaxed);
        if score == SKIP {
            c.skipped.fetch_add(1, Relaxed);
        } else if p.in_check() || mv.is_noisy() {
            c.tactical.fetch_add(1, Relaxed);
        } else if ply < plan.from_ply {
            c.early.fetch_add(1, Relaxed);
        } else if p.rule50 > 80 {
            c.late.fetch_add(1, Relaxed);
        } else {
            let (raw, dice) = (score as i32, rng.next());
            // Decided long ago: one in four is enough.
            let mine = if plan.part == plan.one_in { dice % 8 == 0 } else { dice as usize % plan.one_in == plan.part };
            if !mine || raw.abs() >= 10000 && dice >> 62 != 0 {
                return;
            }
            c.kept.fetch_add(1, Relaxed);
            let r = if raw < 0 { -result } else { result };
            c.table[EDGES.partition_point(|&e| e <= raw.abs())][(r + 1).clamp(0, 2) as usize].fetch_add(1, Relaxed);
            let mut e = encode(p, label[score as u16 as usize] as i32, raw, 0, 20);
            e[28] = (result + 1).clamp(0, 2) as u8;
            out.extend_from_slice(&e);
        }
    };
    let mut at = 0;
    while at + 34 <= d.len() {
        let Some((mut p, mut mv, mut score, mut ply, mut result)) = start(&d[at..at + 32]) else {
            c.bad.fetch_add(1, Relaxed);
            return;
        };
        let more = u16::from_be_bytes([d[at + 32], d[at + 33]]);
        at += 34;
        c.chains.fetch_add(1, Relaxed);
        let mut bits = Bits { d: &d[at..], at: 0 };
        for i in 0..=more {
            if i > 0 {
                p.make(mv);
                (ply, result) = (ply + 1, -result);
                let Some(m) = next(&p, &mut bits) else {
                    c.bad.fetch_add(1, Relaxed);
                    return;
                };
                mv = m;
                score = score.wrapping_neg().wrapping_add(signed(bits.number()));
            }
            if !p.is_legal(mv) {
                c.bad.fetch_add(1, Relaxed);
                return;
            }
            keep(&p, mv, score, ply, result);
        }
        at += bits.at.div_ceil(8);
    }
}

/// `BOJE import <file or -> <out.bjd, + for stdout, - for none> <positions> <threads> <parts> <part> <seed> [first ply] [scale]`
pub fn run(input: &str, output: &str, target: u64, threads: usize, plan: &Plan, seed: u64) {
    let mut from: Box<dyn Read> = if input == "-" { Box::new(std::io::stdin()) } else { Box::new(std::fs::File::open(input).expect("cannot open input")) };
    let sink: Option<Box<dyn Write + Send>> = match output {
        "-" => None,
        "+" => Some(Box::new(std::io::stdout())),
        f => Some(Box::new(std::fs::File::create(f).expect("cannot open output"))),
    };
    let file = sink.map(|f| Mutex::new(std::io::BufWriter::with_capacity(1 << 20, f)));
    let label: Vec<i16> = (0..65536u32)
        .map(|u| {
            let p = chance(u as u16 as i16 as i32).clamp(1e-3, 1.0 - 1e-3);
            (plan.scale * (p / (1.0 - p)).ln()).round() as i16
        })
        .collect();
    let (c, t0) = (Count::default(), Instant::now());
    let (send, recv) = mpsc::sync_channel::<(u64, Vec<u8>)>(2 * threads);
    let recv = Mutex::new(recv);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let (recv, file, label, c) = (&recv, &file, &label, &c);
            sc.spawn(move || {
                let mut out = Vec::new();
                loop {
                    let Ok((n, d)) = recv.lock().unwrap().recv() else { break };
                    out.clear();
                    block(&d, plan, label, &mut Rng(mix(seed ^ (n + 1).wrapping_mul(0x9E37_79B9))), &mut out, c);
                    if let Some(f) = file {
                        f.lock().unwrap().write_all(&out).expect("write failed");
                    }
                }
            });
        }
        let mut n = 0;
        while c.kept.load(Relaxed) < target {
            let mut h = [0u8; 8];
            if from.read_exact(&mut h).is_err() {
                break;
            }
            assert!(&h[..4] == b"BINP", "not a binpack file (block {n})");
            let mut d = vec![0; u32::from_le_bytes(h[4..].try_into().unwrap()) as usize];
            if from.read_exact(&mut d).is_err() {
                break;
            }
            if (n % 256 == 7) == (plan.part == plan.one_in) {
                let _ = send.send((n, d));
            }
            n += 1;
        }
        drop(send);
    });
    if let Some(f) = &file {
        f.lock().unwrap().flush().expect("flush failed");
    }
    let g = |a: &AtomicU64| a.load(Relaxed);
    let all = g(&c.all).max(1);
    let part = |a: &AtomicU64| 100.0 * g(a) as f64 / all as f64;
    eprintln!(
        "finished: {} positions kept of {all} in {} chains, {:.0} s; broken blocks {}; left out: marked {:.1}%, check or capture {:.1}%, early {:.1}%, clock {:.1}%",
        g(&c.kept), g(&c.chains), t0.elapsed().as_secs_f64(), g(&c.bad), part(&c.skipped), part(&c.tactical), part(&c.early), part(&c.late)
    );
    eprintln!("raw score      games   loss   draw    win   mean result  formula");
    for (i, r) in c.table.iter().enumerate() {
        let n: u64 = r.iter().map(g).sum();
        if n > 0 {
            let (lo, hi) = (if i == 0 { 0 } else { EDGES[i - 1] }, if i < 23 { EDGES[i] } else { 32767 });
            let q = |k: usize| g(&r[k]) as f64 / n as f64;
            eprintln!("{lo:>5} to {hi:>5} {n:>9} {:>6.3} {:>6.3} {:>6.3} {:>9.3} {:>12.3}", q(0), q(1), q(2), q(2) + q(1) / 2.0, chance((lo + hi) / 2));
        }
    }
}
