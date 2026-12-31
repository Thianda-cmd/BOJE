//! Self-play: training data and test openings. Format: docs/FORMATS.md.

use crate::position::*;
use crate::search::*;
use crate::tt::TT;
use crate::types::*;
use crate::util::Clock;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Random legal moves from the start; None if the game ended on the way.
fn random_opening(rng: &mut Rng, plies: usize) -> Option<(Position, Vec<u64>)> {
    let mut p = Position::start();
    let mut keys = vec![p.key];
    for _ in 0..plies {
        let l = p.legal_moves();
        if l.n == 0 {
            return None;
        }
        p.make(l.as_slice()[rng.below(l.n)]);
        keys.push(p.key);
    }
    if p.has_legal_move() {
        Some((p, keys))
    } else {
        None
    }
}

fn solo(kb: usize) -> Searcher {
    let sh = Arc::new(Shared::with_tt(TT::with_bytes(kb << 10), 1));
    let mut s = Searcher::new(0, sh);
    s.quiet_output = true;
    *s.p = crate::params::quick();
    s.params_changed();
    s
}

fn think(s: &mut Searcher, p: &Position, keys: &[u64], lim: &Limits) -> (Move, i32, i32) {
    s.sh.tt.new_search();
    s.sh.stop.store(false, Relaxed);
    if let Some(h) = &mut s.harvest {
        h.start();
    }
    s.go(p, keys, lim, Clock::now());
    let l = &s.lines[0];
    (l.mv, l.score, l.depth)
}

/// How self-play spends its nodes. Neighbouring positions of one game are almost
/// copies of each other (86 records carry about as much information as 7
/// independent ones), so moves are chosen by a very short search and only a
/// random few positions get a proper search as their label. The occasional
/// random move adds the kind of odd positions that a search tree is full of.
#[derive(Clone)]
pub struct Plan {
    pub play: Limits,
    pub label: Limits,
    /// Label one position in this many.
    pub every: usize,
    /// One random move in this many plies, 0 = never.
    pub random: usize,
}

/// Plays one game and returns its records plus statistics (result, plies).
fn play(s: &mut Searcher, rng: &mut Rng, plan: &Plan, out: &mut Vec<u8>) -> Option<(u8, usize)> {
    let plies = 7 + rng.below(3);
    let (mut p, mut keys) = random_opening(rng, plies)?;
    // Skip openings that are already decided.
    let (_, v, _) = think(s, &p, &keys, &Limits { nodes: 2000, ..Limits::default() });
    if v.abs() > 350 {
        return None;
    }
    let first = out.len();
    let (mut win, mut quiet_draw) = (0, 0);
    let mut last_sign = 0;
    let start_ply = p.ply;
    // 0 = black wins, 1 = draw, 2 = white wins
    let result = loop {
        let l = p.legal_moves();
        if l.n == 0 {
            break if p.in_check() { if p.stm == 0 { 0 } else { 2 } } else { 1 };
        }
        let n = keys.len();
        let reps = (4..=(p.rule50 as usize).min(n - 1)).step_by(2).filter(|&i| keys[n - 1 - i] == p.key).count();
        if p.rule50 >= 100 || p.insufficient() || reps >= 2 {
            break 1;
        }
        let (mut mv, mut v, _) = think(s, &p, &keys, &plan.play);
        // Decided positions matter less and are over-represented: label them with
        // a probability that falls with the size of the advantage.
        // Games rarely reach the endgame undecided, so sample late positions more.
        let stage = [4.0, 3.0, 2.4, 1.8, 1.3, 1.0, 0.75, 0.55][((p.occ().count_ones() as usize - 2) / 4).min(7)];
        let keep = (260.0 / v.abs().max(1) as f64).min(1.0) * stage / plan.every as f64;
        let label = !p.in_check() && !mv.is_noisy() && v.abs() < 3000 && rng.unit() < keep;
        let mut d = 0;
        if label {
            (mv, v, d) = think(s, &p, &keys, &plan.label);
        }
        let white = if p.stm == 0 { v } else { -v };
        if v.abs() >= MATE_BOUND {
            break if white > 0 { 2 } else { 0 };
        }
        if label && !mv.is_noisy() && v.abs() < 3000 {
            let e = s.static_eval(&p);
            out.extend_from_slice(&encode(&p, v, e, 0, d));
            if let Some(h) = &mut s.harvest {
                for r in &h.buf {
                    out.extend_from_slice(r);
                }
            }
        }
        let sign = white.signum();
        win = if v.abs() >= 1800 && sign == last_sign { win + 1 } else { 0 };
        last_sign = sign;
        quiet_draw = if v.abs() <= 12 && p.ply as usize >= 80 { quiet_draw + 1 } else { 0 };
        if win >= 5 {
            break if white > 0 { 2 } else { 0 };
        }
        if quiet_draw >= 12 {
            break 1;
        }
        if plan.random > 0 && rng.below(plan.random) == 0 && v.abs() < 600 {
            // A random move, but not one that simply loses material.
            for _ in 0..4 {
                let r = l.as_slice()[rng.below(l.n)];
                if p.see_ge(r, 0) {
                    mv = r;
                    break;
                }
            }
        }
        p.make(mv);
        keys.push(p.key);
    };
    for r in out[first..].chunks_exact_mut(REC) {
        r[28] = if r[29] & 1 == 0 { result } else { 2 - result };
    }
    Some((result, (p.ply - start_ply) as usize))
}

pub fn run(path: &str, target: u64, threads: usize, plan: &Plan, seed: u64) {
    let file = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("cannot open output");
    let file = Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file));
    let done = AtomicU64::new(0);
    let games = AtomicU64::new(0);
    let res = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let stop = AtomicBool::new(false);
    let t0 = Instant::now();
    let last = Mutex::new(0u64);
    std::thread::scope(|sc| {
        for id in 0..threads {
            let (file, done, games, res, stop, last) = (&file, &done, &games, &res, &stop, &last);
            std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn_scoped(sc, move || {
                    let mut rng = Rng(mix(seed ^ (id as u64 + 1).wrapping_mul(0x9e37_79b9)));
                    // BOJE_HARVEST=<samples per search>, BOJE_HARVEST_DEPTH=<minimum depth>
                    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
                    let mut s = solo(env("BOJE_DG_KB", 512));
                    if env("BOJE_HARVEST", 0) > 0 {
                        let seed = rng.next();
                        s.harvest = Some(Harvest::new(env("BOJE_HARVEST_DEPTH", 3) as i32, env("BOJE_HARVEST", 0), seed));
                    }
                    let mut buf = Vec::with_capacity(1 << 16);
                    while !stop.load(Relaxed) {
                        buf.clear();
                        let Some((r, _)) = play(&mut s, &mut rng, plan, &mut buf) else { continue };
                        file.lock().unwrap().write_all(&buf).expect("write failed");
                        res[r as usize].fetch_add(1, Relaxed);
                        let g = games.fetch_add(1, Relaxed) + 1;
                        let n = done.fetch_add((buf.len() / REC) as u64, Relaxed) + (buf.len() / REC) as u64;
                        if n >= target {
                            stop.store(true, Relaxed);
                        }
                        let sec = t0.elapsed().as_secs();
                        let mut l = last.lock().unwrap();
                        if sec >= *l + 60 {
                            *l = sec;
                            println!(
                                "{:.2}M positions, {g} games, {:.0} pos/s, black/draw/white {}/{}/{}",
                                n as f64 / 1e6,
                                n as f64 / sec as f64,
                                res[0].load(Relaxed),
                                res[1].load(Relaxed),
                                res[2].load(Relaxed)
                            );
                        }
                    }
                })
                .expect("cannot start a thread");
        }
    });
    file.lock().unwrap().flush().expect("flush failed");
    println!(
        "finished: {} positions from {} games in {:.0} s",
        done.load(Relaxed),
        games.load(Relaxed),
        t0.elapsed().as_secs_f64()
    );
}

/// Balanced, varied openings for test matches.
pub fn openings(count: usize, path: &str, seed: u64) {
    let mut rng = Rng(mix(seed));
    let mut s = solo(8192);
    let lim = Limits { nodes: 12_000, ..Limits::default() };
    let mut seen = std::collections::HashSet::new();
    let mut out = String::new();
    while seen.len() < count {
        let plies = 8 + rng.below(2);
        let Some((p, keys)) = random_opening(&mut rng, plies) else { continue };
        if seen.contains(&p.key) {
            continue;
        }
        let quick = Limits { nodes: 2_000, ..Limits::default() };
        if think(&mut s, &p, &keys, &quick).1.abs() > 260 || think(&mut s, &p, &keys, &lim).1.abs() > 180 {
            continue;
        }
        seen.insert(p.key);
        out += &p.fen();
        out.push('\n');
    }
    std::fs::write(path, out).expect("cannot write openings");
    println!("{count} openings written to {path}");
}

/// No capture or promotion wins material at once and nobody is in check: the
/// kind of position in which the static evaluation is trusted.
fn calm(p: &Position) -> bool {
    if p.in_check() {
        return false;
    }
    let mut l = MoveList::new();
    p.generate::<true, false>(&mut l);
    !l.as_slice().iter().any(|&m| p.see_ge(m, 90))
}

/// New positions from old ones: one to three random legal moves away, calm, no
/// repeats within a source position. They carry no score (0) and are marked as
/// tree samples; a teacher network has to label them. This is what the search
/// asks the evaluation about all day: positions near the game, after odd moves.
pub fn augment(input: &str, output: &str, per: usize, threads: usize, seed: u64) {
    let data = std::fs::read(input).expect("cannot read input");
    let n = data.len() / REC;
    let file = Mutex::new(std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(output).expect("cannot open output")));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let made = AtomicU64::new(0);
    let t0 = Instant::now();
    const CHUNK: usize = 4096;
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut out = Vec::with_capacity(CHUNK * per * REC);
                loop {
                    let c = next.fetch_add(1, Relaxed);
                    if c * CHUNK >= n {
                        break;
                    }
                    let mut rng = Rng(mix(seed ^ (c as u64) << 20));
                    out.clear();
                    for r in data[c * CHUNK * REC..((c + 1) * CHUNK).min(n) * REC].chunks_exact(REC) {
                        let root = decode(r);
                        let mut seen = [0u64; 16];
                        let mut k = 0;
                        for _ in 0..per * 4 {
                            if k >= per.min(16) {
                                break;
                            }
                            let mut p = root;
                            let steps = 1 + (rng.below(2) == 0) as usize + (rng.below(4) == 0) as usize;
                            for _ in 0..steps {
                                let l = p.legal_moves();
                                if l.n == 0 {
                                    break;
                                }
                                p.make(l.as_slice()[rng.below(l.n)]);
                            }
                            if calm(&p) && p.has_legal_move() && !seen[..k].contains(&p.key) {
                                seen[k] = p.key;
                                k += 1;
                                out.extend_from_slice(&encode(&p, 0, 0, 8, 0));
                            }
                        }
                    }
                    made.fetch_add((out.len() / REC) as u64, Relaxed);
                    file.lock().unwrap().write_all(&out).expect("write failed");
                }
            });
        }
    });
    file.lock().unwrap().flush().expect("flush failed");
    println!("{} new positions from {n} in {:.1} s", made.load(Relaxed), t0.elapsed().as_secs_f64());
}

/// One to three random legal moves away from `root`, if the result is calm. The
/// fifty-move counter starts at zero: a network does not see it, so it must not
/// learn from searches that call a won position a draw because of it.
fn neighbour(root: &Position, rng: &mut Rng) -> Option<Position> {
    let mut p = *root;
    let steps = 1 + (rng.below(2) == 0) as usize + (rng.below(4) == 0) as usize;
    for _ in 0..steps {
        let l = p.legal_moves();
        if l.n == 0 {
            break;
        }
        p.make(l.as_slice()[rng.below(l.n)]);
    }
    p.rule50 = 0;
    (calm(&p) && p.has_legal_move()).then_some(p)
}

/// Positions near the games, each judged by a small search. A search of 300 nodes
/// is more than twice as close to the truth as any network that only looks, and
/// costs less than half a millisecond; so the playing network learns to see at
/// once what a short search would find. The last 2% of every file are left out,
/// because the trainer holds them back for its own check.
pub fn deepen(output: &str, target: u64, threads: usize, nodes: u64, seed: u64, files: &[String]) {
    let data: Vec<Vec<u8>> = files.iter().map(|f| std::fs::read(f).expect("cannot read input")).collect();
    let mut ends = Vec::new();
    let mut total = 0;
    for d in &data {
        let n = d.len() / REC;
        total += n - n / 50;
        ends.push(total);
    }
    let file = Mutex::new(std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(output).expect("cannot open output")));
    let (made, tried, spent) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for t in 0..threads {
            let (data, ends, file, made, tried, spent) = (&data, &ends, &file, &made, &tried, &spent);
            let work = move || {
                let mut rng = Rng(mix(seed ^ (t as u64 + 1) << 40));
                let mut s = solo(256);
                let lim = Limits { soft_nodes: nodes, nodes: nodes * 8, ..Limits::default() };
                let mut out = Vec::with_capacity(70_000);
                while made.load(Relaxed) < target {
                    let i = rng.below(total);
                    let f = ends.partition_point(|&e| e <= i);
                    let r = i - if f == 0 { 0 } else { ends[f - 1] };
                    let root = decode(&data[f][r * REC..(r + 1) * REC]);
                    let mut seen = [0u64; 6];
                    // What was a good move in another game misleads a small search: with old
                    // histories its error is five times as large (0.0158 against 0.0032).
                    s.hist.forget_moves();
                    s.hist.begin(s.p.init_cont, s.p.init_pawn, s.p.init_cap);
                    s.hist.forget_corrections();
                    // Neighbours of one position share much of their search tree.
                    for k in 0..6 {
                        let Some(p) = neighbour(&root, &mut rng) else { continue };
                        if seen[..k].contains(&p.key) {
                            continue;
                        }
                        seen[k] = p.key;
                        let (mv, v, d) = think(&mut s, &p, &[p.key], &lim);
                        tried.fetch_add(1, Relaxed);
                        spent.fetch_add(s.nodes, Relaxed);
                        // As in the games: the evaluation answers for quiet positions only.
                        if mv.is_noisy() || v.abs() >= 3000 {
                            continue;
                        }
                        let e = s.static_eval(&p);
                        out.extend_from_slice(&encode(&p, v, e, 8, d));
                    }
                    if out.len() >= 64_000 {
                        made.fetch_add((out.len() / REC) as u64, Relaxed);
                        file.lock().unwrap().write_all(&out).expect("write failed");
                        out.clear();
                    }
                }
                made.fetch_add((out.len() / REC) as u64, Relaxed);
                file.lock().unwrap().write_all(&out).expect("write failed");
            };
            std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(sc, work).unwrap();
        }
    });
    file.lock().unwrap().flush().expect("flush failed");
    let (n, k, sec) = (made.load(Relaxed), tried.load(Relaxed), t0.elapsed().as_secs_f64());
    println!("finished: {n} positions judged by {:.0} nodes each in {sec:.0} s; {:.0}/s, {:.0}% kept", spent.load(Relaxed) as f64 / k.max(1) as f64, n as f64 / sec, 100.0 * n as f64 / k.max(1) as f64);
}

/// Judges the positions of a file again, by searches of a fixed size, and tells how
/// far the old scores were off: a way to compare kinds of labels.
pub fn rejudge(input: &str, output: &str, threads: usize, nodes: u64) {
    let data = std::fs::read(input).expect("cannot read input");
    let n = data.len() / REC;
    let mut out = data[..n * REC].to_vec();
    let part = n.div_ceil(threads).max(1) * REC;
    std::thread::scope(|sc| {
        for piece in out.chunks_mut(part) {
            let work = move || {
                let mut s = solo(1024);
                let lim = Limits { soft_nodes: nodes, nodes: nodes * 8, ..Limits::default() };
                for r in piece.chunks_exact_mut(REC) {
                    let p = decode(r);
                    s.new_game();
                    s.sh.tt.clear();
                    let (_, v, _) = think(&mut s, &p, &[p.key], &lim);
                    let e = s.static_eval(&p);
                    r.copy_within(24..26, 26);
                    r[24..26].copy_from_slice(&(v.clamp(-32000, 32000) as i16).to_le_bytes());
                    r[30..32].copy_from_slice(&(e as i16).to_le_bytes());
                }
            };
            std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(sc, work).unwrap();
        }
    });
    std::fs::write(output, &out).expect("cannot write output");
    let e = |x: &[u8]| 1.0 / (1.0 + (-(i16::from_le_bytes([x[0], x[1]]) as f64) / 400.0).exp());
    let miss = |a: usize| out.chunks_exact(REC).map(|r| (e(&r[24..26]) - e(&r[a..a + 2])).powi(2)).sum::<f64>() / n.max(1) as f64;
    println!("{n} positions, against {nodes} nodes: old scores off by {:.6}, looking only {:.6}", miss(26), miss(30));
}

/// A committee of networks labels positions: the new score is the average of
/// their expected results. The previous score moves to the `seval` field, so that
/// the committee can be compared with the search on held-out data.
pub fn label(input: &str, output: &str, nets: &[String], threads: usize) {
    let data = std::fs::read(input).expect("cannot read input");
    let nets: Vec<_> = nets.iter().map(|n| crate::nnue::load_file(n).expect("network")).collect();
    let n = data.len() / REC;
    let mut out = data[..n * REC].to_vec();
    let t0 = Instant::now();
    let part = n.div_ceil(threads).max(1) * REC;
    std::thread::scope(|sc| {
        for piece in out.chunks_mut(part) {
            let nets = &nets;
            sc.spawn(move || {
                let mut nn: Vec<_> = nets
                    .iter()
                    .map(|&x| {
                        let mut s = crate::nnue::NnState::new();
                        s.set_net(Some(x));
                        s
                    })
                    .collect();
                for r in piece.chunks_exact_mut(REC) {
                    let p = decode(r);
                    let mut sum = 0.0f64;
                    for s in nn.iter_mut() {
                        s.reset(&p);
                        sum += 1.0 / (1.0 + (-(s.evaluate(&p) as f64) / 400.0).exp());
                    }
                    let q = (sum / nn.len() as f64).clamp(1e-4, 1.0 - 1e-4);
                    let v = (400.0 * (q / (1.0 - q)).ln()).round() as i16;
                    r.copy_within(24..26, 26);
                    r[24..26].copy_from_slice(&v.to_le_bytes());
                }
            });
        }
    });
    std::fs::write(output, &out).expect("cannot write output");
    let e = |x: &[u8]| 1.0 / (1.0 + (-(i16::from_le_bytes([x[0], x[1]]) as f64) / 400.0).exp());
    let loss: f64 = out.chunks_exact(REC).map(|r| (e(&r[24..26]) - e(&r[26..28])).powi(2)).sum::<f64>() / n.max(1) as f64;
    println!("{n} positions labelled by {} networks in {:.1} s; mean squared difference to the old scores {loss:.6}", nets.len(), t0.elapsed().as_secs_f64());
}

/// Splits data files into a training and a held-out part: the last `share` of
/// every file is held out, with a gap so that no game is in both.
pub fn split(train: &str, held: &str, share: f64, files: &[String]) {
    let (mut a, mut b) = (std::fs::File::create(train).unwrap(), std::fs::File::create(held).unwrap());
    let (mut na, mut nb) = (0, 0);
    for f in files {
        let d = std::fs::read(f).expect("cannot read input");
        let n = d.len() / REC;
        let cut = n - (n as f64 * share) as usize;
        a.write_all(&d[..cut.saturating_sub(1024) * REC]).unwrap();
        b.write_all(&d[cut * REC..n * REC]).unwrap();
        na += cut.saturating_sub(1024);
        nb += n - cut;
    }
    println!("{na} training, {nb} held-out positions");
}
