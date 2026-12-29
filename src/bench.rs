//! Fixed workload for speed measurements and for spotting accidental changes in
//! behaviour: the node count is a fingerprint of the search. Three of the positions
//! are well known from tests of move generators.

use crate::position::*;
use crate::search::*;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

pub const FENS: [&str; 18] = [
    START_FEN,
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 2 5",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "rnbq1rk1/ppp1bppp/4pn2/3p2B1/2PP4/2N2N2/PP2PPPP/R2QKB1R w KQ - 4 6",
    "r2q1rk1/pb1nbppp/1p2pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 11",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r5k1/1q3ppp/p2bpn2/1p1p4/3P4/1PN1PN2/P1Q2PPP/2R3K1 b - - 1 19",
    "3r2k1/p4ppp/1p2p3/3n4/3P4/P4N2/1P3PPP/2R3K1 w - - 0 22",
    "1r4k1/5ppp/p1Q1p3/3p4/8/1P2P1P1/q4P1P/3R2K1 w - - 0 28",
    "2kr3r/ppp2p1p/2nb1qp1/3p4/3P2b1/2PB1N2/PP1N1PPP/R2QR1K1 w - - 2 14",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/5pk1/6p1/1p1R4/1P2r2P/6P1/5PK1/8 w - - 0 40",
    "4k3/1b3p2/p3p1p1/1p2P2p/1P1B1P1P/P2K2P1/8/8 w - - 0 35",
    "8/8/4k3/2p2p2/2P2P2/4K3/8/8 w - - 0 1",
    "6k1/3q1ppp/8/8/8/8/5PPP/3QR1K1 w - - 0 1",
    "8/1p3k2/p4p2/2P1n1p1/1P2B1P1/P7/5K2/8 b - - 0 45",
];

pub fn run(depth: i32) {
    let sh = Arc::new(Shared::new(16, 1));
    let mut s = Searcher::new(0, sh);
    s.quiet_output = true;
    let mut nodes = 0;
    let t = crate::util::thread_seconds();
    for f in FENS {
        let p = Position::from_fen(f).expect("bench position");
        s.sh.tt.clear();
        s.sh.stop.store(false, Relaxed);
        s.new_game();
        s.go(&p, &[p.key], &Limits { depth, ..Limits::default() }, crate::util::Clock::now());
        nodes += s.nodes;
    }
    let e = (crate::util::thread_seconds() - t).max(1e-3);
    println!("{nodes} nodes {:.0} nps  ({e:.2} s of processor time)", nodes as f64 / e);
    #[cfg(feature = "stats")]
    for (n, c) in STAT_NAMES.iter().zip(STATS.iter()) {
        println!("  {n:15} {}", c.load(Relaxed));
    }
}

/// Rows of facts added for each view at an evaluation, mean over the bench positions: a
/// fingerprint of how the evaluation works, where `run` only tells what the search does.
pub fn rows() {
    let mut nn = crate::nnue::NnState::new();
    let n: usize = FENS.iter().map(|f| { let p = Position::from_fen(f).expect("bench position"); nn.reset(&p); nn.evaluate(&p); nn.rows_added() }).sum();
    println!("{:.2} rows of facts a view", n as f64 / FENS.len() as f64);
}
