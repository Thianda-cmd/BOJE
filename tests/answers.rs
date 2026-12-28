//! Whatever the limit, BOJE answers with a legal move, and work done ahead does not change it.
use boje_core::position::*;
use boje_core::search::*;
use boje_core::tt::TT;
use boje_core::util::Clock;
use std::sync::Arc;

#[test]
fn always_a_legal_move() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            boje_core::init();
            let mut s = Searcher::new(0, Arc::new(Shared::with_tt(TT::new(1), 1)));
            s.quiet_output = true;
            let mut seed = 7u64;
            let mut dice = |n: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % n as u64) as usize
            };
            let mut tried = 0;
            for game in 0..60 {
                let mut p = Position::start();
                for _ in 0..90 {
                    let l = p.legal_moves();
                    if l.as_slice().is_empty() {
                        break;
                    }
                    // Tiny amounts of thinking, one to eight lines, now and then no time at all.
                    s.multipv = 1 + dice(8);
                    let lim = Limits { nodes: 1 + dice(120) as u64, movetime: if dice(5) == 0 { Some(0) } else { None }, ..Limits::default() };
                    s.sh.stop.store(dice(40) == 0, std::sync::atomic::Ordering::Relaxed);
                    s.go(&p, &[p.key], &lim, Clock::now());
                    assert!(l.as_slice().contains(&s.lines[0].mv), "no legal move in {} (game {game})", p.fen());
                    for x in s.lines.iter().filter(|x| x.mv.is_some()) {
                        assert!(l.as_slice().contains(&x.mv));
                    }
                    tried += 1;
                    p.make(l.as_slice()[dice(l.as_slice().len())]);
                }
            }
            assert!(tried > 3000);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A thread with a core of its own prepares evaluations before it knows whether they are needed
/// (see neighbour.rs). Always, never or now and then: the same tree and the same answer.
#[test]
fn work_ahead_changes_nothing() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            boje_core::init();
            for fen in boje_core::bench::FENS {
                let p = Position::from_fen(fen).unwrap();
                let search = |bits: u64| {
                    let mut s = Searcher::new(0, Arc::new(Shared::with_tt(TT::new(1), 1)));
                    s.quiet_output = true;
                    (s.core.alone, s.core.pretend) = (bits & 1 != 0, Some(bits));
                    s.go(&p, &[p.key], &Limits { depth: 11, ..Limits::default() }, Clock::now());
                    (s.nodes, s.lines[0].mv, s.lines[0].score)
                };
                let never = search(0);
                assert_eq!(never, search(!0), "always, {fen}");
                assert_eq!(never, search(0x5a3c_96f0_1e87_d24b), "now and then, {fen}");
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
