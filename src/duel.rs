//! Strength from games that stop early: as soon as the scores are clear enough, the game is over
//! and counts what the score promises. `BOJE trace` writes whole games with the score of every
//! ply, from which rules for stopping can be compared.

use crate::lab::*;
use crate::params::Params;
use crate::params::INFO;
use crate::position::*;
use crate::types::*;
use crate::util::Clock;
use std::sync::atomic::AtomicBool;
use crate::search::*;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// The two sides of a test, as in `ab`: A has the changes, B is the default.
pub struct Sides {
    pub pa: Params,
    pub pb: Params,
    pub nodes: [u64; 2],
    pub nets: [Option<&'static crate::nnue::Net>; 2],
    pub secs: u64,
    pub extra: Vec<(String, i64)>,
}

pub fn sides(nodes: u64, changes: &[String], own: &[&str]) -> Sides {
    let mut s = Sides { pa: Params::default(), pb: Params::default(), nodes: [nodes; 2], nets: [None; 2], secs: u64::MAX, extra: Vec::new() };
    let file = |p: &mut Params, v: &str| {
        for l in std::fs::read_to_string(v).expect("value file").lines() {
            if let Some((k, v)) = l.split('#').next().unwrap().trim().split_once('=') {
                assert!(p.set(k, v.parse().expect("number")), "unknown parameter {k}");
            }
        }
    };
    for c in changes {
        let (k, v) = c.split_once('=').expect("name=value");
        match k {
            "set" => file(&mut s.pa, v),
            "setB" => file(&mut s.pb, v),
            "net" => s.nets[0] = Some(crate::nnue::load_file(v).expect("network")),
            "netB" => s.nets[1] = Some(crate::nnue::load_file(v).expect("network")),
            "secs" => s.secs = v.parse().expect("seconds"),
            "nodesA" => s.nodes[0] = v.parse().expect("nodes"),
            _ if own.contains(&k) => s.extra.push((k.to_string(), v.parse().expect("number"))),
            _ => assert!(s.pa.set(k, v.parse().expect("integer value")), "unknown parameter {k}"),
        }
    }
    s
}

impl Sides {
    pub fn get(&self, k: &str, d: i64) -> i64 {
        self.extra.iter().find(|x| x.0 == k).map(|x| x.1).unwrap_or(d)
    }
    pub fn players(&self) -> (Searcher, Searcher) {
        let (mut a, mut b) = (solo(4096), solo(4096));
        *a.p = self.pa.clone();
        *b.p = self.pb.clone();
        a.params_changed();
        b.params_changed();
        for (s, n) in [&mut a, &mut b].into_iter().zip(self.nets) {
            if let Some(n) = n {
                s.set_net(n);
            }
        }
        (a, b)
    }
}

/// `BOJE trace <pairs> <threads> <nodes> <out> name=value ...`: whole games as in `ab`,
/// one line per game: opening, game (0: A has white), side to move at the start,
/// white's result 2/1/0, then white's score at every ply.
pub fn trace(pairs: usize, threads: usize, nodes: u64, out: &str, changes: &[String]) {
    let books = load_openings();
    let sd = sides(nodes, changes, &[]);
    let salt = std::env::var("BOJE_SALT").ok().and_then(|x| x.parse::<usize>().ok()).unwrap_or(40000);
    let f = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(out).expect("out file"));
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    let end = Settle { win: 2500, wins: 6, flat: 10, flats: 16, from: 100 };
    std::thread::scope(|sc| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, || {
                    let (mut a, mut b) = sd.players();
                    let la = Limits { nodes: sd.nodes[0], ..Limits::default() };
                    let lb = Limits { nodes: sd.nodes[1], ..Limits::default() };
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= pairs || t0.elapsed().as_secs() >= sd.secs {
                            break;
                        }
                        let o = &books[(i + salt) % books.len()];
                        let mut text = String::new();
                        for g in 0..2 {
                            let mut seen = Vec::new();
                            // g = 0: A has white.
                            let r = if g == 0 { game_until(&mut a, &mut b, o, &la, &lb, &end, &mut seen) } else { game_until(&mut b, &mut a, o, &lb, &la, &end, &mut seen) };
                            text += &format!("{} {g} {} {r}", i + salt, o.stm);
                            for s in seen {
                                text += &format!(" {s}");
                            }
                            text.push('\n');
                        }
                        let _ = f.lock().unwrap().write_all(text.as_bytes());
                    }
                })
                .unwrap();
        }
    });
    println!("trace: {} s, {out}", t0.elapsed().as_secs());
}

/// When a duel game stops and what it is worth.
#[derive(Clone, Copy)]
pub struct Stop {
    /// The judge has seen at least `win` for the same side on `wins` of its plies in a row.
    pub win: i32,
    pub wins: i32,
    /// Whose scores count: 0 both, 1 only white's, 2 only black's.
    pub judge: u8,
    /// Value of a stopped game: sigmoid(score / kappa) for white; 0 = a full point.
    pub kappa: f64,
    /// Draw when both sides have seen at most `flat` for `flats` plies from ply `from` on.
    pub flat: i32,
    pub flats: i32,
    pub from: u16,
    /// Stop after this many plies at the latest and take the judge's last score (0 = never).
    pub plies: usize,
}

/// One game; white's expected score in 0..=1. `count` gets the plies played.
pub fn game_value(white: &mut Searcher, black: &mut Searcher, start: &Position, lw: &Limits, lb: &Limits, st: &Stop, count: &mut usize) -> f64 {
    let mut p = *start;
    let mut keys = vec![p.key];
    for s in [&mut *white, &mut *black] {
        s.sh.tt.clear();
        s.new_game();
    }
    let soft = |w: i32| if st.kappa > 0.0 { 1.0 / (1.0 + (-(w as f64) / st.kappa).exp()) } else if w > 0 { 1.0 } else { 0.0 };
    let (mut win, mut dead, mut sign, mut played, mut last) = (0, 0, 0, 0usize, None);
    loop {
        let l = p.legal_moves();
        if l.n == 0 {
            return if !p.in_check() { 0.5 } else if p.stm == 0 { 0.0 } else { 1.0 };
        }
        let n = keys.len();
        let reps = (4..=(p.rule50 as usize).min(n - 1)).step_by(2).filter(|&i| keys[n - 1 - i] == p.key).count();
        if p.rule50 >= 100 || p.insufficient() || reps >= 2 {
            return 0.5;
        }
        if st.plies > 0 && played >= st.plies {
            if let Some(w) = last {
                return if st.kappa > 0.0 { soft(w) } else { 0.5 };
            }
        }
        let (s, lim) = if p.stm == 0 { (&mut *white, lw) } else { (&mut *black, lb) };
        s.sh.tt.new_search();
        s.sh.stop.store(false, Relaxed);
        s.go(&p, &keys, lim, Clock::now());
        let (mv, v) = (s.lines[0].mv, s.lines[0].score);
        let w = if p.stm == 0 { v } else { -v };
        played += 1;
        *count += 1;
        if st.judge == 0 || st.judge == 1 + p.stm as u8 {
            win = if w.abs() >= st.win && w.signum() == sign { win + 1 } else { (w.abs() >= st.win) as i32 };
            sign = w.signum();
            last = Some(w);
            if win >= st.wins {
                return soft(w);
            }
        }
        dead = if w.abs() <= st.flat && p.ply >= st.from { dead + 1 } else { 0 };
        if dead >= st.flats {
            return 0.5;
        }
        p.make(mv);
        keys.push(p.key);
    }
}

/// `BOJE duel <pairs> <threads> <nodes> name=value ...`: as `ab`, but a game stops as soon as two
/// scores in a row, one of each side, say `win` (default 600), and counts sigmoid(score / kappa)
/// (kappa 270; 0 = a full point). `elo0=` and `elo1=` (default 0 and 10) run a sequential
/// test that ends the match as soon as it is decided, unless `fixed=1`. `plies=N` cuts games.
pub fn duel(pairs: usize, threads: usize, nodes: u64, changes: &[String]) {
    let books = load_openings();
    let sd = sides(nodes, changes, &["win", "wins", "kappa", "elo0", "elo1", "fixed", "plies", "judge"]);
    assert!(pairs <= books.len());
    let salt = std::env::var("BOJE_SALT").ok().and_then(|x| x.parse::<usize>().ok()).unwrap_or(40000);
    let kappa = sd.get("kappa", 270) as f64;
    // One network as the only judge favours itself by about 18 Elo: its mistakes in its own favour
    // end games as wins for it. So both sides must see the win, unless judge=1 lets only the scores
    // of B count (good enough where both sides have the same network).
    let both = sd.get("judge", 0) == 0;
    let stop = Stop { win: sd.get("win", 600) as i32, wins: sd.get("wins", 2) as i32, judge: 0, kappa, flat: 20, flats: 10, from: 80, plies: sd.get("plies", 0) as usize };
    let (e0, e1, fixed) = (sd.get("elo0", 0) as f64, sd.get("elo1", 10) as f64, sd.get("fixed", 0) != 0);
    // n, sum, sum of squares of A's score per game in a pair; plies
    let stat = Mutex::new((0.0f64, 0.0f64, 0.0f64, 0usize));
    let done = AtomicBool::new(false);
    // The LLR at the moment the test was decided; pairs still in play then are counted in the Elo only.
    let verdict = Mutex::new(0.0f64);
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    let shrink = { let w = (stop.win as f64).clamp(400.0, 1400.0); if w < 600.0 { 0.73 + 0.18 * (w - 400.0) / 200.0 } else if w < 800.0 { 0.91 + 0.05 * (w - 600.0) / 200.0 } else { 0.96 + 0.04 * (w - 800.0) / 600.0 } };
    let llr = |n: f64, sum: f64, sq: f64| {
        let (m, var) = (sum / n, (sq / n - (sum / n).powi(2)).max(1e-6));
        let (s0, s1) = (0.5 + shrink * e0 / 695.0, 0.5 + shrink * e1 / 695.0);
        (s1 - s0) * (2.0 * m - s0 - s1) * n / (2.0 * var)
    };
    std::thread::scope(|sc| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, || {
                    let (mut a, mut b) = sd.players();
                    let la = Limits { nodes: sd.nodes[0], ..Limits::default() };
                    let lb = Limits { nodes: sd.nodes[1], ..Limits::default() };
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= pairs || t0.elapsed().as_secs() >= sd.secs || done.load(Relaxed) {
                            break;
                        }
                        let o = &books[(i + salt) % books.len()];
                        let mut plies = 0;
                        // The judge is B: black in the first game, white in the second.
                        let v1 = game_value(&mut a, &mut b, o, &la, &lb, &Stop { judge: if both { 0 } else { 2 }, ..stop }, &mut plies);
                        let v2 = game_value(&mut b, &mut a, o, &lb, &la, &Stop { judge: if both { 0 } else { 1 }, ..stop }, &mut plies);
                        let v = (v1 + 1.0 - v2) / 2.0;
                        let mut s = stat.lock().unwrap();
                        *s = (s.0 + 1.0, s.1 + v, s.2 + v * v, s.3 + plies);
                        if !fixed && s.0 >= 30.0 && llr(s.0, s.1, s.2).abs() >= 2.944 && !done.swap(true, Relaxed) {
                            *verdict.lock().unwrap() = llr(s.0, s.1, s.2);
                        }
                    }
                })
                .unwrap();
        }
    });
    let (n, sum, sq, plies) = *stat.lock().unwrap();
    let (m, var) = (sum / n, sq / n - (sum / n).powi(2));
    let l = if done.load(Relaxed) { *verdict.lock().unwrap() } else { llr(n, sum, sq) };
    // Share of the effect that a soft stop at `win` still sees, measured in 861 pairs of games.
    let share = {
        let t = [(400.0, 0.73), (600.0, 0.91), (800.0, 0.96), (1400.0, 1.0)];
        let w = (stop.win as f64).clamp(400.0, 1400.0);
        let i = t.iter().rposition(|x| x.0 <= w).unwrap().min(2);
        t[i].1 + (t[i + 1].1 - t[i].1) * (w - t[i].0) / (t[i + 1].0 - t[i].0)
    };
    println!(
        "{}: {:+.1} +- {:.1} Elo as games would say (read {:+.1} +- {:.1}, a stop at {} sees {:.0}%), {} pairs, {:.0} plies a game, sd of a pair {:.0}, {:.0} s; test of {e0} against {e1}: {} (LLR {l:+.2})",
        changes.join(" "),
        695.0 * (m - 0.5) / share,
        1.96 * 695.0 * (var / n).sqrt() / share,
        695.0 * (m - 0.5),
        1.96 * 695.0 * (var / n).sqrt(),
        stop.win,
        100.0 * share,
        n,
        plies as f64 / n / 2.0,
        695.0 * var.sqrt(),
        t0.elapsed().as_secs_f64(),
        if l >= 2.944 { "ACCEPTED, better" } else if l <= -2.944 { "REJECTED" } else { "open" }
    );
    if done.load(Relaxed) {
        println!("  stopped by the test: the Elo above is then tied to the number of pairs and is not a fair measurement (fixed=1 measures)");
    }
}

/// SPSA with duel games (soft, early endings): BOJE_SPSA_WIN (600), BOJE_SPSA_KAPPA (270, 0 = full
/// points), BOJE_SPSA_PLIES (0 = no limit). Otherwise exactly `spsa`.
/// SPSA: every pair of games perturbs all listed parameters at once and nudges
/// them towards the winner. Prints the values as it goes.
pub fn spsa2(pairs: usize, threads: usize, nodes: u64, names: &[String], out: &str) {
    let books = load_openings();
    // Names are prefixes; a leading minus excludes. BOJE_SPSA_START=<file> begins
    // with the values of an earlier run, BOJE_SPSA_SECS=<n> ends it early, BOJE_SPSA_FROM=<k>
    // goes on after k pairs. BOJE_SPSA_STEP=<d>: trial steps end at 1/d of each range.
    // Twice the step gives four times the pull towards the optimum for the same noise.
    // BOJE_SPSA_RATE: learning rate at the end. BOJE_SPSA_LOG=<file>: one line per pair.
    let (no, yes): (Vec<&String>, Vec<&String>) = names.iter().partition(|n| n.starts_with('-'));
    let list: Vec<&(&str, i32, i32, i32)> = INFO
        .iter()
        .filter(|x| yes.is_empty() || yes.iter().any(|n| x.0.starts_with(n.as_str())))
        .filter(|x| !no.iter().any(|n| x.0.starts_with(&n[1..])))
        .collect();
    let mut start: Vec<f64> = list.iter().map(|x| x.1 as f64).collect();
    if let Ok(f) = std::env::var("BOJE_SPSA_START") {
        for l in std::fs::read_to_string(&f).expect("start values").lines() {
            if let Some((k, v)) = l.split('#').next().unwrap().trim().split_once('=') {
                if let Some(i) = list.iter().position(|x| x.0 == k) {
                    start[i] = v.parse().expect("number");
                }
            }
        }
    }
    let secs: u64 = std::env::var("BOJE_SPSA_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX);
    let number = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (from, step, r_end) = (number("BOJE_SPSA_FROM", 0.0) as usize, number("BOJE_SPSA_STEP", 20.0), number("BOJE_SPSA_RATE", 0.0040));
    let stop = Stop { win: number("BOJE_SPSA_WIN", 600.0) as i32, wins: 2, judge: 0, kappa: number("BOJE_SPSA_KAPPA", 270.0), flat: 20, flats: 10, from: 60, plies: number("BOJE_SPSA_PLIES", 0.0) as usize };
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
            s += &format!("{}={}  # was {}\n", x.0, v.round() as i32, x.1);
        }
        let _ = std::fs::write(out, s);
    };
    std::thread::scope(|sc| {
        for id in 0..threads {
            let (theta, next, books, list, write, log, stop) = (&theta, &next, &books, &list, &write, &log, &stop);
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
                            list.iter().map(|x| ((x.3 - x.2) as f64 / step).max(0.5) * (n / kf).powf(gamma)).collect();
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
                        let mut plies = 0;
                        let r = 2.0 * (game_value(&mut a, &mut b, o, &lim, &lim, &stop, &mut plies) - game_value(&mut b, &mut a, o, &lim, &lim, &stop, &mut plies));
                        if let Some(f) = log {
                            let bits: String = flips.chunks(4).map(|c| char::from_digit(c.iter().fold(0, |t, &x| t * 2 + (x > 0.0) as u32), 16).unwrap()).collect();
                            let _ = writeln!(f.lock().unwrap(), "{k} {r:.3} {plies} {:.0} {bits}", t0.elapsed().as_secs_f64());
                        }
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
    write(&theta.lock().unwrap(), pairs);
    println!("spsa finished in {:.0} s, values in {out}", t0.elapsed().as_secs_f64());
}

