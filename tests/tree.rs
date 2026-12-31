//! The relations change the evaluation and nothing else.
//!
//! 1. `cargo test --release --features same --test tree`: relations without weight, looked at cheaply first, against the same network without relations:
//!    the same tree, node by node, in long endings and middle games (BOJE_TREE=<nodes>, 3,000,000 for each place and engine).
//! 2. `cargo test --release --features check --test tree`: relations with weight; every look of the search, cheap or full, is compared with one by a state that
//!    has kept nothing, and so is every evaluation that the hash table gives back (BOJE_CHECKED=<nodes>, 1,500,000 for each place and network).
//!    BOJE_TESTNET may name one more network with relations. `threads`: the same with 1 to 16 threads (BOJE_THREADS=<most>) that share
//!    a small table.
//! One place: `... --test tree -- place_03`. The counters need --test-threads=1. The program must have relations: BOJE_RELW=1024 if its
//! network has none.
#![cfg(any(feature = "same", feature = "check"))]
mod made;
use boje_core::check::{FROM_TABLE, LOOKS, STRANGE};
use boje_core::nnue::Net;
use boje_core::position::Position;
use boje_core::search::*;
use boje_core::tt::TT;
use boje_core::types::{Move, Rng};
use boje_core::uci::Pool;
use boje_core::util::Clock;
use made::*;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// Eight endings, most of them with positions that come back by other ways again and again, and six middle games.
const PLACES: [&str; 14] = [
    "8/5pk1/6p1/8/8/6P1/5PK1/3R3r w - - 0 1",
    "8/pp3k2/2p2p2/2P1pPp1/PP2P1P1/5K2/8/8 w - - 0 1",
    "8/5pk1/4q1p1/7p/7P/5QP1/5PK1/8 w - - 0 1",
    "8/5k2/3bp1p1/p2p2P1/P2P1B2/4K3/8/8 w - - 0 1",
    "8/5pk1/6p1/p2n3p/P6P/3N2P1/5PK1/8 w - - 0 1",
    "8/1r3pk1/5np1/7p/3B3P/6P1/2R2PK1/8 w - - 0 1",
    "r7/5pk1/p5p1/1p6/1P6/P5P1/5PK1/2R5 w - - 0 1",
    "8/1P3k2/8/5p2/3K4/6p1/1p4P1/8 w - - 0 1",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r2q1rk1/pb1nbppp/1p2pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 0 11",
    "2kr3r/ppp2p1p/2nb1qp1/3p4/3P2b1/2PB1N2/PP1N1PPP/R2QR1K1 w - - 2 14",
    "r5k1/1q3ppp/p2bpn2/1p1p4/3P4/1PN1PN2/P1Q2PPP/2R3K1 b - - 1 19",
    "2r1kb1r/1b1n1ppp/p2ppn2/1p6/3NPP2/1BN5/PPP3PP/R1B2RK1 w k - 0 12",
];

/// Values of the hash table that were not the position's own, by where they come from: a position with the same place and the same 16
/// bits of the key (for the table it is the same one); one with the same place only (half of an entry is older than the other half:
/// several threads); nowhere (a fault).
fn traced(tt: &TT) -> [usize; 3] {
    let strange = std::mem::take(&mut *STRANGE.lock().unwrap());
    let looks = std::mem::take(&mut *LOOKS.lock().unwrap());
    let mut at = std::collections::HashMap::new();
    strange.iter().for_each(|x| drop(at.insert(tt.slot(x.0), Vec::new())));
    for l in looks {
        if let Some(v) = at.get_mut(&tt.slot(l.0)) {
            v.push(l);
        }
    }
    let mut n = [0; 3];
    for (key, v, cheap, fen) in strange {
        let same = |x: &&(u64, i16, bool)| x.0 != key && (x.1, x.2) == (v, cheap);
        let from = &at[&tt.slot(key)];
        let kind = if from.iter().filter(same).any(|x| x.0 as u16 == key as u16) { 0 } else if from.iter().filter(same).count() > 0 { 1 } else { 2 };
        if kind == 2 {
            println!("NOBODY'S VALUE: {v}{} for {fen}", if cheap { " (cheap)" } else { "" });
        }
        n[kind] += 1;
    }
    n
}

struct Tree {
    nodes: u64,
    trail: u64,
    best: (Move, i32),
    /// See `FROM_TABLE`.
    table: [u64; 3],
    /// See `traced`.
    from: [usize; 3],
}

fn from_table() -> [u64; 3] {
    [0, 1, 2].map(|k: usize| FROM_TABLE[k].swap(0, Relaxed))
}

/// One search from an empty memory. Now and then the evaluation is prepared before the table is asked, as on a computer with a free neighbour.
fn grow(n: &'static Net, fen: &str, nodes: u64) -> Tree {
    let p = Position::from_fen(fen).unwrap();
    let mut s = Searcher::new(0, Arc::new(Shared::new(16, 1)));
    s.quiet_output = true;
    s.core.pretend = Some(0x5a3c_96f0_1e87_d24b);
    s.set_net(n);
    from_table();
    s.go(&p, &[p.key], &Limits { nodes, ..Limits::default() }, Clock::now());
    Tree { nodes: s.nodes, trail: s.trail, best: (s.lines[0].mv, s.lines[0].score), table: from_table(), from: traced(&s.sh.tt) }
}

fn asked(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|x| x.parse().ok()).unwrap_or(default)
}

fn place(k: usize) {
    with_stack(move || {
        boje_core::init();
        let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
        let mut rng = Rng(5);
        if cfg!(feature = "same") {
            let nodes = asked("BOJE_TREE", 3_000_000);
            let a = grow(kept("ordinary".into(), || file.clone()), PLACES[k], nodes);
            for (name, families, cheap) in [("contacts", CONTACTS, true), ("pairs", TRUE_PAIRS, true), ("contacts, always the full look", CONTACTS, false), ("pairs, always the full look", TRUE_PAIRS, false)] {
                let b = grow(kept(format!("{name} without weight"), || related(&file, &families, 0, cheap, &mut rng)), PLACES[k], nodes);
                assert_eq!((a.nodes, a.trail, a.best), (b.nodes, b.trail, b.best), "another tree with {name}: {}", PLACES[k]);
                println!("place {k}, {name}: the same {} nodes one after the other; {} values of the hash table belonged to another position", b.nodes, b.table[1]);
            }
        } else {
            let nodes = asked("BOJE_CHECKED", 1_500_000);
            let mut nets = vec![("contacts", CONTACTS), ("pairs", TRUE_PAIRS)].into_iter().map(|(name, f)| (name, kept(name.into(), || related(&file, &f, 2, true, &mut rng)))).collect::<Vec<_>>();
            if let Ok(f) = std::env::var("BOJE_TESTNET") {
                nets.push(("BOJE_TESTNET", kept("BOJE_TESTNET".into(), || std::fs::read(f).unwrap())));
            }
            for (name, n) in nets {
                let t = grow(n, PLACES[k], nodes);
                let strange = t.table[1];
                println!("place {k}, {name}: every look right in {} nodes; of {} values from the hash table {strange} belonged to another position, all of them to one with the same 16 bits of the key ({} by chance equal to the cheap value)", t.nodes, t.table[0], t.table[2]);
                // One thread cannot mix two entries.
                assert!(t.from[0] as u64 == strange && t.from[1] + t.from[2] == 0 && strange * 2000 <= t.table[0], "{:?}", t.from);
            }
        }
    });
}

macro_rules! places {
    ($($name:ident $k:literal)*) => { $( #[test] fn $name() { place($k); } )* };
}
places!(place_00 0 place_01 1 place_02 2 place_03 3 place_04 4 place_05 5 place_06 6 place_07 7 place_08 8 place_09 9 place_10 10 place_11 11 place_12 12 place_13 13);

/// Several threads write into the same small table. A value may belong to another position (16 bits of the key are compared, and half of an entry may be
/// older than the other half). The mark that it is only a cheap one is part of the number and goes with it. Every strange value is traced to the look that it
/// comes from (`traced`).
#[test]
fn threads() {
    with_stack(|| {
        boje_core::init();
        let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
        if !cfg!(feature = "check") {
            return println!("NOT TESTED: needs --features check");
        }
        // A wrong look in a helper must not stay unnoticed.
        std::panic::set_hook(Box::new(|x| {
            println!("{x}");
            std::process::exit(101);
        }));
        let nets = [("contacts", CONTACTS), ("pairs", TRUE_PAIRS)].map(|(name, f)| (name, kept(name.into(), || related(&file, &f, 2, true, &mut Rng(5)))));
        let (nodes, most) = (asked("BOJE_CHECKED", 1_500_000), asked("BOJE_THREADS", 16) as usize);
        for ((name, n), threads) in nets.into_iter().flat_map(|n| [1, 2, 4, 8, 16].map(|t| (n, t))).filter(|x| x.1 <= most) {
            let sh = Arc::new(Shared::with_tt(TT::with_bytes(1 << 18), threads));
            let mut pool = Pool::new(&sh, threads);
            pool.each(|s| {
                s.quiet_output = true;
                s.set_net(n);
            });
            from_table();
            let mut all = 0;
            for fen in PLACES {
                let p = Position::from_fen(fen).unwrap();
                sh.stop.store(false, Relaxed);
                pool.go(&p, &[p.key], &Limits { nodes: nodes / 6 / threads as u64, ..Limits::default() }, Clock::now());
                pool.each(|s| all += s.nodes);
            }
            let t = from_table();
            let from = traced(&sh.tt);
            let strange = t[1];
            println!("{name}, {threads} threads: {all} nodes; of {} values from the hash table {strange} belonged to another position: {} to one with the same 16 bits of the key, {} to one that shared the entry with another thread, {} to nobody ({} by chance equal to the cheap value)", t[0], from[0], from[1], from[2], t[2]);
            assert!(all > nodes && from[2] == 0 && (threads > 1 || from[1] == 0) && strange * 200 <= t[0]);
        }
        let _ = std::panic::take_hook();
    });
}
