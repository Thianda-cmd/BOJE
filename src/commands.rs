//! `BOJE` alone speaks UCI. With one of the words below as its first argument it does that job and ends.

use crate::position::*;
use crate::*;

/// BOJE from its start to its end. `network` is for the program for every PC (folder everybody),
/// where the network is there once and most of the parts have none inside.
pub fn start(network: &[u8]) {
    crate::init();
    if nnue::default_net().is_none() && !network.is_empty() {
        nnue::set_default(nnue::load_bytes(network).expect("the network for all parts"));
    }
    // The default 1 MB main stack is too small for a deep search.
    std::thread::Builder::new().stack_size(32 << 20).spawn(work).unwrap().join().unwrap();
}

fn work() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: u64| a.get(i).and_then(|x| x.parse().ok()).unwrap_or(d);
    if matches!(a.first().map(|s| s.as_str()), Some("datagen" | "ab" | "trace" | "duel" | "spsa2" | "settle" | "endings" | "spsa" | "openings" | "style" | "augment" | "label" | "deepen" | "rejudge" | "import")) {
        util::be_nice();
    }
    match a.first().map(|s| s.as_str()) {
        #[cfg(all(feature = "prof", windows))]
        Some("prof") => prof::profile(|| bench::run(num(1, 17) as i32)),
        Some("bench") => bench::run(num(1, 12) as i32),
        Some("rows") => bench::rows(),
        Some("micro") => micro::run(),
        Some("rules") => web::serve(),
        Some("perft") => {
            let fen = if a.len() > 2 { a[2..].join(" ") } else { START_FEN.to_string() };
            let p = Position::from_fen(&fen).expect("bad FEN");
            let t = std::time::Instant::now();
            let n = p.perft(num(1, 5) as u32);
            println!("{n} ({:.0} Mnps)", n as f64 / t.elapsed().as_secs_f64() / 1e6);
        }
        // openings <count> <out.fen> [seed]: balanced random openings
        Some("openings") => datagen::openings(num(1, 1000) as usize, &a[2], num(3, 1)),
        // datagen <file> <positions> <threads> <label nodes> <seed> [play nodes] [label 1 in] [random 1 in]
        Some("datagen") => {
            let soft = |n: u64| search::Limits { soft_nodes: n, nodes: n * 8, ..Default::default() };
            let plan = datagen::Plan {
                play: soft(num(6, 150)),
                label: soft(num(4, 2000)),
                every: num(7, 7).max(1) as usize,
                random: num(8, 20) as usize,
            };
            datagen::run(&a[1], num(2, 1_000_000), num(3, 1) as usize, &plan, num(5, 1))
        }
        Some("eval") => {
            let p = Position::from_fen(&a[1..].join(" ")).expect("bad FEN");
            let sh = std::sync::Arc::new(search::Shared::new(1, 1));
            println!("{}", search::Searcher::new(0, sh).static_eval(&p));
        }
        // evals <list of FENs>: one static evaluation per line
        Some("evals") => {
            let sh = std::sync::Arc::new(search::Shared::new(1, 1));
            let mut s = search::Searcher::new(0, sh);
            for l in std::fs::read_to_string(&a[1]).expect("list of FENs").lines() {
                println!("{}", s.static_eval(&Position::from_fen(l).expect("bad FEN")));
            }
        }
        // augment <in.bjd> <out.bjd> <new positions per record> <threads> [seed]
        Some("augment") => datagen::augment(&a[1], &a[2], num(3, 4) as usize, num(4, 1) as usize, num(5, 1)),
        // label <in.bjd> <out.bjd> <threads> <network> ...
        Some("label") => datagen::label(&a[1], &a[2], &a[4..], num(3, 1) as usize),
        // deepen <out.bjd> <positions> <threads> <nodes each> <seed> <file of games> ...
        Some("deepen") => datagen::deepen(&a[1], num(2, 1_000_000), num(3, 1) as usize, num(4, 200), num(5, 1), &a[6..]),
        // rejudge <in.bjd> <out.bjd> <threads> <nodes>
        Some("rejudge") => datagen::rejudge(&a[1], &a[2], num(3, 1) as usize, num(4, 5000)),
        // split <train out> <held-out out> <percent held out> <file> ...
        Some("split") => datagen::split(&a[1], &a[2], num(3, 2) as f64 / 100.0, &a[4..]),
        // import <file or -> <out> <positions> <threads> <parts> <part> <seed> <first ply> <scale>
        Some("import") => {
            let plan = import::Plan { one_in: num(5, 1) as usize, part: num(6, 0) as usize, from_ply: num(8, 16) as u16, scale: num(9, 400) as f64 };
            import::run(&a[1], &a[2], num(3, 1_000_000), num(4, 1) as usize, &plan, num(7, 1))
        }
        Some("endings") => lab::endings(num(1, 10) as usize, num(2, 2) as usize, num(3, 20000)),
        Some("settle") => lab::settle(num(1, 200) as usize, num(2, 2) as usize, num(3, 10000)),
        // trace <pairs> <threads> <nodes> <out> name=value ...: whole games with every score
        Some("trace") => duel::trace(num(1, 100) as usize, num(2, 1) as usize, num(3, 8000), &a[4], &a[5..]),
        // duel <pairs> <threads> <nodes> name=value ...: like ab, but stops when the answer is clear
        Some("duel") => duel::duel(num(1, 100) as usize, num(2, 1) as usize, num(3, 8000), &a[4..]),
        // spsa2 <pairs> <threads> <nodes> <out file> [name prefixes ...]: tuning on soft results
        Some("spsa2") => duel::spsa2(num(1, 1000) as usize, num(2, 1) as usize, num(3, 8000), &a[5..], &a[4]),
        // ab <pairs> <threads> <nodes> name=value ...: a match between two settings
        Some("ab") => lab::ab(num(1, 100) as usize, num(2, 1) as usize, num(3, 8000), &a[4..]),
        // style <pairs> <threads> <nodes> name=value ...
        Some("style") => lab::style(num(1, 100) as usize, num(2, 1) as usize, num(3, 8000), &a[4..]),
        // spsa <pairs> <threads> <nodes> <out file> [name prefixes ...]
        Some("spsa") => lab::spsa(num(1, 1000) as usize, num(2, 1) as usize, num(3, 8000), &a[5..], &a[4]),
        _ => uci::run(),
    }
}
