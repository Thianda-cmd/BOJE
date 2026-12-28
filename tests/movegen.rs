//! Move generator against published node counts, plus internal consistency.

use boje_core::position::Position;
use boje_core::types::*;

const CASES: [(&str, u32, u64); 9] = [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6, 119060324),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7, 178633661),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551),
    ("3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1134888),
    ("8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1440467),
    ("r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1274206),
];

#[test]
fn perft_counts() {
    boje_core::attacks::init();
    for (fen, d, want) in CASES {
        assert_eq!(Position::from_fen(fen).unwrap().perft(d), want, "{fen}");
    }
}

/// Incremental state equals a rebuild from FEN; the legality filter and the
/// check detector agree with the generator.
#[test]
fn consistency() {
    boje_core::attacks::init();
    let mut n = 0;
    for (fen, ..) in CASES {
        walk(&Position::from_fen(fen).unwrap(), 3, &mut n);
    }
    assert!(n > 8000);
}

fn walk(p: &Position, d: u32, n: &mut u64) {
    let q = Position::from_fen(&p.fen()).unwrap();
    assert_eq!((q.key, q.pawn_key, q.np_key), (p.key, p.pawn_key, p.np_key), "{}", p.fen());
    assert_eq!((q.minor_key, q.major_key), (p.minor_key, p.major_key));
    assert_eq!((q.checkers, q.pinned, q.board), (p.checkers, p.pinned, p.board));
    let l = p.legal_moves();
    let ni = p.node_info();
    if *n % 97 == 0 {
        for raw in 0..=65535u16 {
            let m = Move(raw);
            assert_eq!(p.is_legal(m), l.as_slice().contains(&m), "{} {} {raw:04x}", p.fen(), m.uci());
        }
    }
    *n += 1;
    for &m in l.as_slice() {
        let mut c = *p;
        c.make(m);
        assert_eq!(p.gives_check(m, &ni), c.checkers != 0, "{} {}", p.fen(), m.uci());
        if d > 1 {
            walk(&c, d - 1, n);
        }
    }
}

/// `can_repeat` against brute force. It must never miss a legal move that leads
/// back to an earlier position. Extra hits are fine when the opponent could have
/// gone from the earlier position straight to this one (the detour gained
/// nothing); anything else can only be a move that is illegal for king safety.
/// With `own` the man that differs must be ours: then the opponent's way back is
/// not taken for one of ours.
#[test]
fn upcoming_repetition() {
    boje_core::init();
    repetition(false);
    repetition(true);
}

fn repetition(own: bool) {
    let mut rng = Rng(99);
    let (mut yes, mut missed, mut mirrored, mut unexplained, mut total) = (0, 0, 0, 0, 0);
    let after = |p: &Position, m: Move| {
        let mut c = *p;
        c.make(m);
        c.key
    };
    for _ in 0..3000 {
        let mut line = vec![Position::from_fen("4k2r/5p2/8/8/8/2N5/5P2/R3K3 w - - 0 1").unwrap()];
        for ply in 0..40usize {
            let p = *line.last().unwrap();
            let l = p.legal_moves();
            if l.n == 0 {
                break;
            }
            if ply > 0 {
                let keys: Vec<u64> = line.iter().map(|x| x.key).collect();
                let lim = (p.rule50 as usize).min(ply - 1);
                let past = &line[line.len() - 1 - lim..line.len() - 1];
                let brute = l.as_slice().iter().any(|&m| past.iter().any(|q| q.key == after(&p, m)));
                let fast = p.can_repeat(&keys, ply, own);
                total += 1;
                yes += brute as u32;
                missed += (brute && !fast) as u32;
                if fast && !brute {
                    let direct = past.iter().any(|q| {
                        q.stm != p.stm && q.legal_moves().as_slice().iter().any(|&m| after(q, m) == p.key)
                    });
                    if direct {
                        mirrored += 1;
                    } else {
                        unexplained += 1;
                    }
                }
            }
            let mut c = p;
            c.make(l.as_slice()[rng.below(l.n)]);
            line.push(c);
        }
    }
    println!("own {own}: {total} positions: {yes} repeatable, {missed} missed, {mirrored} mirrored, {unexplained} unexplained");
    assert!(yes > 1000 && missed == 0 && unexplained * 100 < yes && (if own { mirrored == 0 } else { mirrored > 100 }));
}

/// Training records survive the trip back into a position.
#[test]
fn record_round_trip() {
    boje_core::init();
    let mut rng = Rng(5);
    for _ in 0..300 {
        let mut p = Position::start();
        for _ in 0..rng.below(120) {
            let l = p.legal_moves();
            if l.n == 0 {
                break;
            }
            p.make(l.as_slice()[rng.below(l.n)]);
        }
        let r = boje_core::position::encode(&p, -123, 45, 2, 9);
        let q = boje_core::position::decode(&r);
        assert_eq!((q.board, q.types, q.colors, q.stm, q.checkers, q.pinned), (p.board, p.types, p.colors, p.stm, p.checkers, p.pinned));
        assert_eq!((q.pawn_key, q.np_key, q.rule50), (p.pawn_key, p.np_key, p.rule50));
        assert_eq!(i16::from_le_bytes([r[24], r[25]]), -123);
    }
}

/// The shortcut for exchanges that nobody can answer gives what the full count gives.
#[test]
fn exchanges_at_a_node() {
    boje_core::init();
    let mut rng = Rng(99);
    let (mut short, mut all) = (0, 0);
    for f in boje_core::bench::FENS {
        for _ in 0..60 {
            let mut p = Position::from_fen(f).unwrap();
            for _ in 0..90 {
                let l = p.legal_moves();
                if l.n == 0 {
                    break;
                }
                let ni = p.node_info();
                for &m in l.as_slice() {
                    for x in [-900, -331, -101, -100, -25, 0, 1, 100, 101, 221, 330, 500, 860, 961] {
                        assert_eq!(p.see_ge_at(m, x, &ni), p.see_ge(m, x), "{} {} {x}", p.fen(), m.uci());
                    }
                    all += 1;
                    short += (!has(ni.threats, m.from()) && !has(ni.threats, m.to())) as usize;
                }
                p.make(l.as_slice()[rng.below(l.n)]);
            }
        }
    }
    assert!(3 * short > all, "{short} of {all}");
}
