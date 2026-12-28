//! In-process experiments: quick A/B matches between two parameter sets at a
//! fixed node budget, and SPSA tuning. Both sides run in the same process, so
//! there is no protocol overhead. For matches between two programs take a match
//! program that starts both of them.

use crate::params::{Params, INFO};
use crate::position::*;
use crate::search::*;
use crate::tt::TT;
use crate::types::*;
use crate::util::Clock;
use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub fn solo(kb: usize) -> Searcher {
    let sh = Arc::new(Shared::with_tt(TT::with_bytes(kb << 10), 1));
    let mut s = Searcher::new(0, sh);
    s.quiet_output = true;
    s
}

pub fn think(s: &mut Searcher, p: &Position, keys: &[u64], lim: &Limits) -> (Move, i32) {
    s.sh.tt.new_search();
    s.sh.stop.store(false, Relaxed);
    s.go(p, keys, lim, Clock::now());
    (s.lines[0].mv, s.lines[0].score)
}

/// When a game counts as decided before it is over: both sides have seen at least `win`
/// for `wins` plies in a row, or at most `flat` for `flats` plies from ply `from` on.
#[derive(Clone, Copy)]
pub struct Settle {
    pub win: i32,
    pub wins: i32,
    pub flat: i32,
    pub flats: i32,
    pub from: u16,
}

/// For matches: nearly to the end.
pub const LATE: Settle = Settle { win: 1400, wins: 5, flat: 20, flats: 10, from: 80 };

/// For tuning: 1.4% of the games end otherwise than called, a quarter of the time is saved
/// (measured with `BOJE settle` at 10,000 nodes).
pub const EARLY: Settle = Settle { win: 800, wins: 4, flat: 20, flats: 10, from: 60 };

/// One game from `start`. Returns 2, 1 or 0 for a white win, draw, black win.
pub fn game(white: &mut Searcher, black: &mut Searcher, start: &Position, lw: &Limits, lb: &Limits) -> i32 {
    game_until(white, black, start, lw, lb, &LATE, &mut Vec::new())
}

/// The same with other rules for the end; `seen` gets white's score of every ply.
pub fn game_until(
    white: &mut Searcher,
    black: &mut Searcher,
    start: &Position,
    lw: &Limits,
    lb: &Limits,
    end: &Settle,
    seen: &mut Vec<i32>,
) -> i32 {
    let mut p = *start;
    let mut keys = vec![p.key];
    for s in [&mut *white, &mut *black] {
        s.sh.tt.clear();
        s.new_game();
    }
    let (mut win, mut dead, mut sign) = (0, 0, 0);
    loop {
        let l = p.legal_moves();
        if l.n == 0 {
            return if !p.in_check() { 1 } else if p.stm == 0 { 0 } else { 2 };
        }
        let n = keys.len();
        let reps = (4..=(p.rule50 as usize).min(n - 1)).step_by(2).filter(|&i| keys[n - 1 - i] == p.key).count();
        if p.rule50 >= 100 || p.insufficient() || reps >= 2 {
            return 1;
        }
        let (s, lim) = if p.stm == 0 { (&mut *white, lw) } else { (&mut *black, lb) };
        let (mv, v) = think(s, &p, &keys, lim);
        let w = if p.stm == 0 { v } else { -v };
        seen.push(w);
        win = if w.abs() >= end.win && w.signum() == sign { win + 1 } else { 0 };
        sign = w.signum();
        dead = if w.abs() <= end.flat && p.ply >= end.from { dead + 1 } else { 0 };
        if win >= end.wins {
            return if w > 0 { 2 } else { 0 };
        }
        if dead >= end.flats {
            return 1;
        }
        p.make(mv);
        keys.push(p.key);
    }
}

/// The openings of all matches here, one FEN a line: openings.fen in the current folder, or the file
/// that BOJE_OPENINGS names. `BOJE openings 5000 openings.fen` makes one.
pub fn load_openings() -> Vec<Position> {
    let f = std::env::var("BOJE_OPENINGS").unwrap_or("openings.fen".into());
    let s = std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("{f}: {e}"));
    s.lines().filter_map(|l| Position::from_fen(l).ok()).collect()
}

/// Elo and 95% margin from counts of pair scores 0, 0.5, 1, 1.5, 2.
pub fn elo(penta: &[u64; 5]) -> (f64, f64) {
    let n: u64 = penta.iter().sum();
    if n < 2 {
        return (0.0, f64::INFINITY);
    }
    let nf = n as f64;
    let mean = penta.iter().enumerate().map(|(i, &c)| c as f64 * i as f64 / 4.0).sum::<f64>() / nf;
    let var = penta.iter().enumerate().map(|(i, &c)| c as f64 * (i as f64 / 4.0 - mean).powi(2)).sum::<f64>() / nf;
    let e = |x: f64| {
        let x = x.clamp(1e-4, 1.0 - 1e-4);
        -400.0 * (1.0 / x - 1.0).log10()
    };
    let d = 1.96 * (var / nf).sqrt();
    (e(mean), (e(mean + d) - e(mean - d)) / 2.0)
}

/// `BOJE ab <pairs> <threads> <nodes> name=value ...`: A has the changes, B is
/// the default. `nodesA=N` gives A a different budget, `net=FILE` and
/// `netB=FILE` give A or B a network, `hceB=1` makes B use the hand-written evaluation, `secs=N` stops
/// after about N seconds.
pub fn ab(pairs: usize, threads: usize, nodes: u64, changes: &[String]) {
    let books = load_openings();
    let mut pa = Params::default();
    let mut na = nodes;
    let mut hce_b = false;
    let mut nets: [Option<&'static crate::nnue::Net>; 2] = [None; 2];
    let mut budget = u64::MAX;
    for c in changes {
        let (k, v) = c.split_once('=').expect("name=value");
        if k == "set" {
            for l in std::fs::read_to_string(v).expect("value file").lines() {
                if let Some((k, v)) = l.split('#').next().unwrap().trim().split_once('=') {
                    assert!(pa.set(k, v.parse().expect("number")), "unknown parameter {k}");
                }
            }
            continue;
        }
        if k == "net" || k == "netB" {
            nets[(k == "netB") as usize] = Some(crate::nnue::load_file(v).expect("network"));
            continue;
        }
        let v: i32 = v.parse().expect("integer value");
        if k == "secs" {
            budget = v as u64;
        } else if k == "hceB" {
            hce_b = v != 0;
        } else if k == "nodesA" {
            na = v as u64;
        } else {
            assert!(pa.set(k, v), "unknown parameter {k}");
        }
    }
    // Fixed-node games are deterministic: a repeated opening is a repeated game.
    assert!(pairs <= books.len(), "only {} openings for {pairs} pairs", books.len());
    let penta: Vec<AtomicU64> = (0..5).map(|_| AtomicU64::new(0)).collect();
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    let salt = std::env::var("BOJE_SALT").ok().and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, || {
                    let (mut a, mut b) = (solo(4096), solo(4096));
                    *a.p = pa.clone();
                    a.params_changed();
                    b.force_hce = hce_b;
                    for (s, n) in [&mut a, &mut b].into_iter().zip(nets) {
                        if let Some(n) = n {
                            s.set_net(n);
                        }
                    }
                    let la = Limits { nodes: na, ..Limits::default() };
                    let lb = Limits { nodes, ..Limits::default() };
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= pairs || t0.elapsed().as_secs() >= budget {
                            break;
                        }
                        let o = &books[(i + salt) % books.len()];
                        let s = game(&mut a, &mut b, o, &la, &lb) + 2 - game(&mut b, &mut a, o, &lb, &la);
                        penta[s as usize].fetch_add(1, Relaxed);
                    }
                })
                .unwrap();
        }
    });
    let c: [u64; 5] = std::array::from_fn(|i| penta[i].load(Relaxed));
    let (e, d) = elo(&c);
    println!("{}: {e:+.1} +- {d:.1} Elo, {} games, pairs {c:?}, {:.0} s", changes.join(" "), 2 * c.iter().sum::<u64>(), t0.elapsed().as_secs_f64());
}

/// SPSA: every pair of games perturbs all listed parameters at once and nudges
/// them towards the winner. Prints the values as it goes.
pub fn spsa(pairs: usize, threads: usize, nodes: u64, names: &[String], out: &str) {
    let books = load_openings();
    // Names are prefixes; a leading minus excludes. BOJE_SPSA_START=<file> begins
    // with the values of an earlier run, BOJE_SPSA_SECS=<n> ends it early, BOJE_SPSA_FROM=<k>
    // goes on after k pairs. BOJE_SPSA_STEP=<d>: trial steps end at 1/d of each range.
    // Twice the step gives four times the pull towards the optimum for the same noise.
    // BOJE_SPSA_RATE: learning rate at the end. BOJE_SPSA_LOG=<file>: one line per pair.
    // BOJE_SPSA_TABLE=<file> replaces all that by lines "name=start # minimum maximum step".
    let (no, yes): (Vec<&String>, Vec<&String>) = names.iter().partition(|n| n.starts_with('-'));
    let number = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let step = number("BOJE_SPSA_STEP", 20.0);
    // Name, today's value, minimum, maximum, trial step at the end.
    let mut list: Vec<(&str, i32, i32, i32, f64)> = INFO
        .iter()
        .filter(|x| yes.is_empty() || yes.iter().any(|n| x.0.starts_with(n.as_str())))
        .filter(|x| !no.iter().any(|n| x.0.starts_with(&n[1..])))
        .map(|x| (x.0, x.1, x.2, x.3, ((x.3 - x.2) as f64 / step).max(0.5)))
        .collect();
    if let Ok(f) = std::env::var("BOJE_SPSA_TABLE") {
        let text = std::fs::read_to_string(&f).expect("table of settings");
        list = text
            .lines()
            .filter_map(|l| {
                let (head, note) = l.split_once('#')?;
                let name = head.trim().split_once('=')?.0;
                let v: Vec<f64> = note.split(';').next()?.split_whitespace().map(|x| x.parse().expect("number in the table")).collect();
                let x = INFO.iter().find(|x| x.0 == name).unwrap_or_else(|| panic!("unknown setting {name}"));
                Some((x.0, x.1, v[0] as i32, v[1] as i32, v[2]))
            })
            .collect();
        std::env::set_var("BOJE_SPSA_START", &f);
    }
    let mut start: Vec<f64> = list.iter().map(|x| x.1 as f64).collect();
    if let Ok(f) = std::env::var("BOJE_SPSA_START") {
        for l in std::fs::read_to_string(&f).expect("start values").lines() {
            if let Some((k, v)) = l.split('#').next().unwrap().trim().split_once('=') {
                if let Some(i) = list.iter().position(|x| x.0 == k) {
                    // An earlier run also wrote the value before rounding.
                    start[i] = l.split("exactly ").nth(1).unwrap_or(v).trim().parse().expect("number");
                }
            }
        }
    }
    let secs: u64 = std::env::var("BOJE_SPSA_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX);
    let (from, r_end) = (number("BOJE_SPSA_FROM", 0.0) as usize, number("BOJE_SPSA_RATE", 0.0040));
    let theta = Mutex::new(start);
    let next = AtomicUsize::new(from);
    let t0 = Instant::now();
    let (alpha, gamma) = (0.602, 0.101);
    let n = pairs as f64;
    let big_a = 0.1 * n;
    let log = std::env::var("BOJE_SPSA_LOG").ok().map(|f| {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&f).expect("log file");
        let names: Vec<&str> = list.iter().map(|x| x.0).collect();
        writeln!(f, "# {pairs} pairs from {from}, {nodes} nodes, step 1/{step}, rate {r_end}: {}", names.join(" ")).unwrap();
        Mutex::new(f)
    });
    let write = |th: &[f64], k: usize| {
        let mut s = format!("# after {k} pairs, {:.0} s\n", t0.elapsed().as_secs_f64());
        for (x, v) in list.iter().zip(th) {
            s += &format!("{}={}  # was {} exactly {v:.4}\n", x.0, v.round() as i32, x.1);
        }
        let _ = std::fs::write(out, s);
    };
    std::thread::scope(|sc| {
        for id in 0..threads {
            let (theta, next, books, list, write, log) = (&theta, &next, &books, &list, &write, &log);
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, move || {
                    let mut rng = Rng(mix(0xB07E + id as u64 * 7919 + from as u64 * 65537));
                    let kb = if nodes > 40_000 { 16384 } else { 4096 };
                    let (mut a, mut b) = (solo(kb), solo(kb));
                    let lim = Limits { nodes, ..Limits::default() };
                    loop {
                        let k = next.fetch_add(1, Relaxed);
                        if k >= pairs || t0.elapsed().as_secs() >= secs {
                            break;
                        }
                        let kf = k as f64 + 1.0;
                        let flips: Vec<f64> = list.iter().map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
                        let ck: Vec<f64> =
                            list.iter().map(|x| x.4 * (n / kf).powf(gamma)).collect();
                        let base = theta.lock().unwrap().clone();
                        for (s, dir) in [(&mut a, 1.0), (&mut b, -1.0)] {
                            for i in 0..list.len() {
                                let v = base[i] + dir * ck[i] * flips[i];
                                // Randomised rounding keeps small steps unbiased.
                                let v = (v + rng.unit()).floor().clamp(list[i].2 as f64, list[i].3 as f64);
                                s.p.set(list[i].0, v as i32);
                            }
                            s.params_changed();
                        }
                        let o = &books[rng.below(books.len())];
                        let mut seen = Vec::new();
                        let r = game_until(&mut a, &mut b, o, &lim, &lim, &EARLY, &mut seen) - game_until(&mut b, &mut a, o, &lim, &lim, &EARLY, &mut seen);
                        if let Some(f) = log {
                            let bits: String = flips.chunks(4).map(|c| char::from_digit(c.iter().fold(0, |t, &x| t * 2 + (x > 0.0) as u32), 16).unwrap()).collect();
                            let _ = writeln!(f.lock().unwrap(), "{k} {r} {} {:.0} {bits}", seen.len(), t0.elapsed().as_secs_f64());
                        }
                        let r = r as f64;
                        let rk = r_end * ((big_a + n) / (big_a + kf)).powf(alpha) * (kf / n).powf(2.0 * gamma);
                        let mut th = theta.lock().unwrap();
                        for i in 0..list.len() {
                            th[i] = (th[i] + rk * ck[i] * r * flips[i]).clamp(list[i].2 as f64, list[i].3 as f64);
                        }
                        if k % 50 == 49 {
                            write(&th, k + 1);
                        }
                    }
                })
                .unwrap();
        }
    });
    // Every thread took one number more than it played.
    write(&theta.lock().unwrap(), next.load(Relaxed).saturating_sub(threads).min(pairs));
    println!("spsa finished in {:.0} s, values in {out}", t0.elapsed().as_secs_f64());
}

/// How early can games be called decided? Plays games to the end and looks back:
/// `BOJE settle <games> <threads> <nodes>`.
pub fn settle(games: usize, threads: usize, nodes: u64) {
    let books = load_openings();
    let salt: usize = std::env::var("BOJE_SALT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let next = AtomicUsize::new(0);
    let logs: Mutex<Vec<(i32, Vec<i32>)>> = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, || {
                    let (mut a, mut b) = (solo(4096), solo(4096));
                    let lim = Limits { nodes, ..Limits::default() };
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= games {
                            break;
                        }
                        let mut seen = Vec::new();
                        let o = &books[(salt + i * 37) % books.len()];
                        let r = game_until(&mut a, &mut b, o, &lim, &lim, &Settle { win: 3000, wins: 6, flat: 0, flats: 60, from: 200 }, &mut seen);
                        logs.lock().unwrap().push((r, seen));
                    }
                })
                .unwrap();
        }
    });
    let l = logs.into_inner().unwrap();
    let plies: usize = l.iter().map(|x| x.1.len()).sum();
    let n = l.len() as f64;
    println!("{} games, {:.0} plies each, {:.0}% draws", l.len(), plies as f64 / n, 100.0 * l.iter().filter(|x| x.0 == 1).count() as f64 / n);
    let first = |s: &[i32], len: usize, ok: &dyn Fn(usize, i32) -> bool| -> Option<usize> {
        let mut k = 0;
        for (i, &w) in s.iter().enumerate() {
            k = if ok(i, w) && (k == 0 || w.signum() == s[i - 1].signum() || w.abs() < 100) { k + 1 } else { ok(i, w) as usize };
            if k >= len {
                return Some(i + 1);
            }
        }
        None
    };
    for win in [300, 400, 500, 600, 800, 1000, 1400] {
        for len in [4, 8] {
            let (mut hit, mut wrong, mut saved) = (0, 0, 0);
            for (r, s) in &l {
                if let Some(i) = first(s, len, &|_, w| w.abs() >= win) {
                    hit += 1;
                    wrong += (*r != if s[i - 1] > 0 { 2 } else { 0 }) as usize;
                    saved += s.len() - i;
                }
            }
            println!("win {win:>5} for {len} plies: {hit:>4} games, {wrong:>3} ended otherwise ({:.1}%), {:.0}% of all plies saved", 100.0 * wrong as f64 / (hit.max(1)) as f64, 100.0 * saved as f64 / plies as f64);
        }
    }
    for (flat, len, from) in [(5, 8, 40), (8, 8, 40), (12, 8, 40), (12, 10, 60), (20, 10, 60), (20, 10, 80), (20, 16, 60), (30, 12, 80)] {
        let (mut hit, mut wrong, mut saved) = (0, 0, 0);
        for (r, s) in &l {
            if let Some(i) = first(s, len, &|i, w| w.abs() <= flat && i >= from) {
                hit += 1;
                wrong += (*r != 1) as usize;
                saved += s.len() - i;
            }
        }
        println!("draw {flat:>3} for {len} plies from {from}: {hit:>4} games, {wrong:>3} ended otherwise ({:.1}%), {:.0}% saved", 100.0 * wrong as f64 / (hit.max(1)) as f64, 100.0 * saved as f64 / plies as f64);
    }
}

/// Won endings from random positions, to be won before the fifty-move rule. A check for
/// every new version: `BOJE endings <per kind> <threads> <nodes>`.
pub fn endings(per: usize, threads: usize, nodes: u64) {
    const KINDS: [(&str, &str); 7] = [
        ("queen", "KQk"),
        ("rook", "KRk"),
        ("two bishops", "KBBk"),
        ("rook and pawn against rook, king in front", "KRPkr"),
        ("two pawns", "KPPk"),
        ("bishop and knight", "KBNk"),
        ("queen against rook", "KQkr"),
    ];
    let next = AtomicUsize::new(0);
    let won: Vec<(AtomicU64, AtomicU64)> = KINDS.iter().map(|_| Default::default()).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, || {
                    let (mut a, mut b) = (solo(8192), solo(8192));
                    let lim = Limits { nodes, ..Limits::default() };
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= per * KINDS.len() {
                            break;
                        }
                        let k = i % KINDS.len();
                        let mut rng = Rng(mix(0xE7D + i as u64 * 104729));
                        let start = loop {
                            let mut sq = [' '; 64];
                            let mut colours = Vec::new();
                            for c in KINDS[k].1.chars() {
                                let q = loop {
                                    let q = if KINDS[k].1 == "KRPkr" {
                                        // A bridge can always be built here (Lucena), whatever the rooks do.
                                        match c { 'K' => 57, 'P' => 49, 'k' => 59, 'R' => 2 + 8 * rng.below(5), _ => rng.below(4) * 8 }
                                    } else {
                                        rng.below(64)
                                    };
                                    if sq[q] == ' ' && (c != 'P' || q == 49 || (8..40).contains(&q)) {
                                        break q;
                                    }
                                };
                                sq[q] = c;
                                if c == 'B' {
                                    colours.push((q / 8 + q) & 1);
                                }
                            }
                            if colours.len() == 2 && colours[0] == colours[1] {
                                continue;
                            }
                            let rows: Vec<String> = (0..8).rev().map(|r| sq[r * 8..r * 8 + 8].iter().map(|&c| if c == ' ' { '1' } else { c }).collect()).collect();
                            let Ok(p) = Position::from_fen(&format!("{} w - - 0 1", rows.join("/"))) else { continue };
                            let mut other = p;
                            other.make_null();
                            // Nobody in check, nothing to win or lose at once.
                            let takes = |q: &Position| q.legal_moves().as_slice().iter().any(|m| m.is_noisy());
                            if !p.in_check() && !other.in_check() && !takes(&p) && !takes(&other) && p.has_legal_move() && other.has_legal_move() {
                                break p;
                            }
                        };
                        let (t, mut seen) = (Instant::now(), Vec::new());
                        let r = game_until(&mut a, &mut b, &start, &lim, &lim, &Settle { win: i32::MAX, wins: 9, flat: -1, flats: 9, from: 0 }, &mut seen);
                        if std::env::var("BOJE_VERBOSE").is_ok() {
                            println!("{} {} plies {:.1} s", KINDS[k].0, seen.len(), t.elapsed().as_secs_f64());
                        }
                        won[k].0.fetch_add((r == 2) as u64, Relaxed);
                        won[k].1.fetch_add(1, Relaxed);
                        if r != 2 {
                            println!("not won: {}", start.fen());
                        }
                    }
                })
                .unwrap();
        }
    });
    for (k, w) in KINDS.iter().zip(&won) {
        println!("{:<42} {:>3} of {} won", k.0, w.0.load(Relaxed), w.1.load(Relaxed));
    }
}

/// What a style looks like on the board, counted over a match against the normal
/// BOJE: `BOJE style <pairs> <threads> <nodes> name=value ...`.
#[derive(Default, Clone)]
struct Looks {
    moves: u64,
    /// Moves that give up at least a pawn and a half at once, in positions BOJE
    /// still likes, without being forced to.
    sacs: u64,
    checks: u64,
    captures: u64,
    pressure: i64,
}

pub fn style(pairs: usize, threads: usize, nodes: u64, changes: &[String]) {
    let books = load_openings();
    let mut pa = Params::default();
    let mut budget = u64::MAX;
    for c in changes {
        let (k, v) = c.split_once('=').expect("name=value");
        let v: i32 = v.parse().expect("integer value");
        if k == "secs" {
            budget = v as u64;
        } else {
            assert!(pa.set(k, v), "unknown parameter {k}");
        }
    }
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    let all: Mutex<(Vec<u64>, [Looks; 2], u64, u64, u64)> = Mutex::new((vec![0; 5], Default::default(), 0, 0, 0));
    std::thread::scope(|sc| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, || {
                    let mut e = [solo(4096), solo(4096)];
                    *e[0].p = pa.clone();
                    e[0].params_changed();
                    let lim = Limits { nodes, ..Limits::default() };
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= pairs || t0.elapsed().as_secs() >= budget {
                            break;
                        }
                        let (mut pair, mut looks, mut plies, mut draws) = (0, <[Looks; 2]>::default(), 0, 0);
                        for g in 0..2 {
                            let mut p = books[i % books.len()];
                            let mut keys = vec![p.key];
                            for s in e.iter_mut() {
                                s.sh.tt.clear();
                                s.new_game();
                            }
                            let (mut win, mut dead, mut sign) = (0, 0, 0);
                            let first = p.stm as usize;
                            let r = loop {
                                let l = p.legal_moves();
                                if l.n == 0 {
                                    break if !p.in_check() { 1 } else if p.stm == 0 { 0 } else { 2 };
                                }
                                let n = keys.len();
                                let reps = (4..=(p.rule50 as usize).min(n - 1)).step_by(2).filter(|&i| keys[n - 1 - i] == p.key).count();
                                if p.rule50 >= 100 || p.insufficient() || reps >= 2 {
                                    break 1;
                                }
                                let who = (p.stm as usize ^ first ^ g) & 1;
                                let (mv, v) = think(&mut e[who], &p, &keys, &lim);
                                let k = &mut looks[who];
                                k.moves += 1;
                                k.captures += mv.is_capture() as u64;
                                k.pressure += crate::style::pressure(&p, p.stm as usize) as i64;
                                if !p.in_check() && l.n > 1 && v > -150 && v < 1500 && !p.see_ge(mv, -150) {
                                    k.sacs += 1;
                                }
                                let w = if p.stm == 0 { v } else { -v };
                                win = if w.abs() >= 1600 && w.signum() == sign { win + 1 } else { 0 };
                                sign = w.signum();
                                dead = if w.abs() <= 15 && p.ply >= 100 { dead + 1 } else { 0 };
                                if win >= 6 {
                                    break if w > 0 { 2 } else { 0 };
                                }
                                if dead >= 14 {
                                    break 1;
                                }
                                p.make(mv);
                                k.checks += p.in_check() as u64;
                                keys.push(p.key);
                                plies += 1;
                            };
                            draws += (r == 1) as u64;
                            // The first player of game g is engine g.
                            let white = first ^ g;
                            pair += if white == 0 { r } else { 2 - r };
                        }
                        let mut a = all.lock().unwrap();
                        a.0[pair as usize] += 1;
                        for (x, y) in a.1.iter_mut().zip(&looks) {
                            x.moves += y.moves;
                            x.sacs += y.sacs;
                            x.checks += y.checks;
                            x.captures += y.captures;
                            x.pressure += y.pressure;
                        }
                        a.2 += plies;
                        a.3 += draws;
                        a.4 += 2;
                    }
                })
                .unwrap();
        }
    });
    let (c, looks, plies, draws, games) = all.into_inner().unwrap();
    let (e, d) = elo(&[c[0], c[1], c[2], c[3], c[4]]);
    let g = games.max(1) as f64;
    println!("{}: {e:+.1} +- {d:.1} Elo in {games} games, {:.0}% draws, {:.0} half-moves per game", changes.join(" "), 100.0 * draws as f64 / g, plies as f64 / g);
    for (n, k) in ["styled", "normal"].iter().zip(&looks) {
        let m = k.moves.max(1) as f64;
        println!(
            "  {n}: {:.2} sacrifices, {:.1} checks, {:.1} captures per game; king pressure {:.0}",
            k.sacs as f64 / g,
            k.checks as f64 / g,
            k.captures as f64 / g,
            k.pressure as f64 / m
        );
    }
}

