//! Networks of format 3: the SIMD evaluation and its portable twin against a
//! plain implementation written from docs/FORMATS.md and docs/RELATIONS.md, on random
//! networks and random games. The network that comes with BOJE has this format; in
//! builds for format 2 there is nothing to test here.

use boje_core::facts;
use boje_core::nnue::{self, NnState, FACTS, KEEP, KING_BUCKETS, L1, L2, L3, OUT_BUCKETS, SW};
use boje_core::position::Position;
use boje_core::rel::{CONTACT, PAIRS, PPAIR, RELW};
use boje_core::types::*;

const N: usize = 2 * L1;

struct Plain {
    w: Vec<i8>,
    b: Vec<i16>,
    /// [8 states][768][SW], then the rows of the other facts
    sw: Vec<i8>,
    map: [u8; 64],
    /// Per bucket: w2 [L2][N], and s2, b2, of a third layer w3 [L3][2 * L2], b3 and its weights in the output, w4 for clamp, w4 for squares, b4.
    w2: Vec<Vec<i8>>,
    f: Vec<Vec<f32>>,
    /// Families of relations, each with its first row; [rows][L1]
    families: Vec<(u32, usize)>,
    rel: Vec<i8>,
}

/// The groups of facts in the order of the file, and their numbers of rows.
const GROUPS: [(u32, usize); 9] = [
    (facts::FORM, 6912),
    (facts::PAWNS, 384),
    (facts::SHELTER, 120),
    (facts::REACH, 320),
    (facts::CHECKS, 24),
    (facts::PINS, 1536),
    (facts::PUSH, 768),
    (facts::PASSER, 640),
    (facts::FINER, 40960),
];

/// `given`: the facts that the file has rows for. The others count nothing. `most`: the
/// largest weight of a row; up to 63 the program adds them in a faster way. `relations`:
/// families with their numbers of rows, seen by the last RELW neurons.
fn random_net(rng: &mut Rng, given: u32, most: i32, relations: &[(u32, usize)]) -> (Plain, Vec<u8>) {
    let mut r = |lim: i32| rng.below(2 * lim as usize + 1) as i32 - lim;
    let w: Vec<i8> = (0..KING_BUCKETS * 768 * L1).map(|_| r(60) as i8).collect();
    let b: Vec<i16> = (0..L1).map(|_| r(200) as i16).collect();
    // Row 0, a pawn on a1, has to be empty.
    let mut sw: Vec<i8> = (0..8 * 768 * SW).map(|i| if i < SW { 0 } else { r(most) as i8 }).collect();
    let mut sw_file = sw.clone();
    for (bit, rows) in GROUPS.iter().filter(|g| FACTS & g.0 != 0) {
        let part: Vec<i8> = (0..rows * SW).map(|_| if given & bit != 0 { r(if *rows > 5000 { 40 } else { most }) as i8 } else { 0 }).collect();
        sw.extend(&part);
        if given & bit != 0 {
            sw_file.extend(&part);
        }
    }
    let mut map = [0u8; 64];
    for (i, m) in map.iter_mut().enumerate() {
        *m = ((i * 7) % KING_BUCKETS) as u8;
    }
    let mut w2 = Vec::new();
    let mut f = Vec::new();
    for _ in 0..OUT_BUCKETS {
        // Output i sees the group of four g if g - i is one of the rotations.
        w2.push((0..L2 * N).map(|at| if (at % N / 4 + 16 - at / N) % 16 < KEEP { r(127) as i8 } else { 0 }).collect());
        let mut x: Vec<f32> = (0..L2).map(|_| 1e-5 + r(1000) as f32 * 9e-9).collect();
        x.extend((0..L2).map(|_| r(1000) as f32 * 1e-3));
        x.extend((0..L3 * (2 * L2 + 2) + 2 * L2 + 1).map(|_| r(1000) as f32 * 1.7e-3));
        f.push(x);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"BOJENET3");
    for v in [L1 as u32, KING_BUCKETS as u32, OUT_BUCKETS as u32, 1, 255, 254, 400] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&map);
    out.extend_from_slice(&(L2 as u32).to_le_bytes());
    out.extend_from_slice(&(L3 as u32).to_le_bytes());
    out.extend_from_slice(&[0, 1, 2, 1, 1, if given != 0 { 16 } else if SW > 0 { 4 } else { 0 }, 0, KEEP as u8]);
    out.extend_from_slice(&(SW as u32).to_le_bytes());
    out.extend_from_slice(&given.to_le_bytes());
    out.resize(128, 0);
    out.extend(w.iter().map(|&x| x as u8));
    for x in &b {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend(sw_file.iter().map(|&x| x as u8));
    for (a, x) in w2.iter().zip(&f) {
        let a: &Vec<i8> = a;
        out.extend(a.iter().map(|&x| x as u8));
        x.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
    }
    let (mut families, mut rows) = (Vec::new(), 0);
    if !relations.is_empty() {
        out.extend_from_slice(b"BOJEREL1");
        for x in [L1, relations.len()].into_iter().map(|x| x as u32).chain(relations.iter().flat_map(|&(bit, n)| [bit, n as u32])) {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for &(bit, n) in relations {
            families.push((bit, rows));
            rows += n;
        }
    }
    // One row in five has large weights.
    let rel: Vec<i8> = (0..rows * L1).map(|i| if i % L1 < L1 - RELW { 0 } else { r(if i / L1 % 5 == 0 { 63 } else { 6 }) as i8 }).collect();
    out.extend(rel.iter().map(|&x| x as u8));
    (Plain { w, b, sw, map, w2, f, families, rel }, out)
}

/// Would a man of this kind and colour on `from` attack `to`? Walks the board.
fn attacks(p: &Position, kind: usize, by: usize, from: usize, to: usize) -> bool {
    let (df, dr) = (to as i32 % 8 - from as i32 % 8, to as i32 / 8 - from as i32 / 8);
    let (af, ar) = (df.abs(), dr.abs());
    let straight = df == 0 || dr == 0;
    match kind {
        _ if from == to => false,
        PAWN => af == 1 && dr == if by == WHITE { 1 } else { -1 },
        KNIGHT => af * ar == 2,
        KING => af.max(ar) == 1,
        _ => (straight && kind != BISHOP || af == ar && kind != ROOK) && between(from, to).iter().all(|&s| p.board[s] == NO_PIECE),
    }
}

/// The squares between two squares on a common line or diagonal.
fn between(from: usize, to: usize) -> Vec<usize> {
    let (df, dr) = (to as i32 % 8 - from as i32 % 8, to as i32 / 8 - from as i32 / 8);
    let step = dr.signum() * 8 + df.signum();
    (1..df.abs().max(dr.abs())).map(|k| (from as i32 + k * step) as usize).collect()
}

/// Colour and kind of the man on a square.
fn man(p: &Position, sq: usize) -> Option<(usize, usize)> {
    let pc = p.board[sq];
    (pc != NO_PIECE).then_some(((pc >> 3) as usize, (pc & 7) as usize))
}

/// The least kind of man of colour `by` that attacks `to`.
fn least_attacker(p: &Position, to: usize, by: usize) -> Option<usize> {
    (0..64).filter_map(|from| man(p, from).filter(|&(c, k)| c == by && attacks(p, k, c, from, to)).map(|m| m.1)).min()
}

/// Rows of the facts behind the attacked men in one view, square by square from
/// their definitions in docs/FORMATS.md. `turn` turns a square into the view.
fn plain_facts(p: &Position, persp: usize, turn: usize) -> Vec<usize> {
    let mut rows = Vec::new();
    let mut at = 8 * 768;
    let side = |c: usize| (c != persp) as usize;
    let place = |sq: usize| {
        let (c, k) = man(p, sq).unwrap();
        (side(c) * 6 + k) * 64 + (sq ^ turn)
    };
    let is = |sq: usize, c: usize, k: usize| man(p, sq) == Some((c, k));
    // Is `to` attacked by men of this colour and kind?
    let hit = |c: usize, k: usize, to: usize| (0..64).any(|from| is(from, c, k) && attacks(p, k, c, from, to));
    let hit_by_any = |c: usize, to: usize| (0..6).any(|k| hit(c, k, to));
    let owned = |c: usize, sq: usize| man(p, sq).is_some_and(|m| m.0 == c);
    let king = [p.king_sq(WHITE), p.king_sq(BLACK)];
    let up = |c: usize| if c == WHITE { 1 } else { -1 };

    let pawns: Vec<(usize, usize)> = (0..64).filter_map(|s| man(p, s).filter(|m| m.1 == PAWN).map(|m| (s, m.0))).collect();
    if FACTS & facts::FORM != 0 {
        for &(s, c) in &pawns {
            // Own and enemy pawns by files to the side and ranks ahead.
            let near = |own: bool, test: &dyn Fn(i32, i32) -> bool| {
                pawns.iter().any(|&(t, d)| t != s && (d == c) == own && test((t as i32 % 8 - s as i32 % 8).abs(), (t as i32 / 8 - s as i32 / 8) * up(c)))
            };
            let guarded = near(true, &|df, dr| df == 1 && dr == -1);
            let support = match near(true, &|df, dr| df == 1 && dr == 0) {
                true if guarded => 5,
                true => 3,
                false if guarded => 4,
                false if near(true, &|df, dr| df == 1 && dr < 0) => 2,
                false if near(true, &|df, _| df == 1) => 0,
                false => 1,
            };
            let trouble = if near(false, &|df, dr| df == 1 && dr == 1) { 2 } else { near(false, &|df, dr| df == 1 && dr > 0) as usize };
            let ahead = near(false, &|df, dr| df == 0 && dr > 0) as usize + 2 * near(true, &|df, dr| df == 0 && dr > 0) as usize;
            let form = support + 6 * trouble + 18 * ahead;
            rows.push(at + form * 96 + side(c) * 48 + (s ^ turn) - 8);
        }
        at += 6912;
    }
    if FACTS & facts::PAWNS != 0 {
        for s in 0..64 {
            let Some((c, PAWN)) = man(p, s) else { continue };
            let (f, r) = (s as i32 % 8, s as i32 / 8);
            let others = |c: usize| (0..64).filter(move |&t| t != s && is(t, c, PAWN)).map(|t| (t as i32 % 8, t as i32 / 8));
            let ahead = |r2: i32| (r2 - r) * up(c) > 0;
            let index = side(c) * 64 + (s ^ turn);
            if !others(c ^ 1).any(|(f2, r2)| (f2 - f).abs() <= 1 && ahead(r2)) {
                rows.push(at + index);
            }
            if !others(c).any(|(f2, _)| (f2 - f).abs() == 1) {
                rows.push(at + 128 + index);
            }
            if others(c).any(|(f2, r2)| f2 == f && ahead(r2)) {
                rows.push(at + 256 + index);
            }
        }
        at += 384;
    }
    if FACTS & facts::SHELTER != 0 {
        for c in 0..2 {
            for k in 0..6 {
                let near = |t: usize| t == king[c] || attacks(p, KING, c, king[c], t);
                let n = (0..64).filter(|&t| near(t) && hit(c ^ 1, k, t)).count();
                rows.push(at + (side(c) * 6 + k) * 10 + n);
            }
        }
        at += 120;
    }
    if FACTS & facts::REACH != 0 {
        for c in 0..2 {
            for k in KNIGHT..=KING {
                if (0..64).any(|t| is(t, c, k)) {
                    let n = (0..64).filter(|&t| hit(c, k, t) && !owned(c, t) && !hit(c ^ 1, PAWN, t)).count();
                    rows.push(at + (side(c) * 5 + k - 1) * 32 + n.min(31));
                }
            }
        }
        at += 320;
    }
    if FACTS & facts::CHECKS != 0 {
        for c in 0..2 {
            for k in KNIGHT..=QUEEN {
                let good = |t: usize| hit(c, k, t) && attacks(p, k, c ^ 1, king[c ^ 1], t) && !owned(c, t) && !hit_by_any(c ^ 1, t);
                let n = (0..64).filter(|&t| good(t)).count();
                if n > 0 {
                    rows.push(at + (side(c) * 4 + k - 1) * 3 + n.min(3) - 1);
                }
            }
        }
        at += 24;
    }
    if FACTS & facts::PINS != 0 {
        for c in 0..2 {
            for s in 0..64 {
                let Some((d, k)) = man(p, s) else { continue };
                let (df, dr) = ((s % 8).abs_diff(king[c] % 8), (s / 8).abs_diff(king[c] / 8));
                let line = (df == 0 || dr == 0) && (k == ROOK || k == QUEEN);
                let diagonal = df == dr && (k == BISHOP || k == QUEEN);
                if d == c || s == king[c] || !line && !diagonal {
                    continue;
                }
                let men: Vec<usize> = between(king[c], s).into_iter().filter(|&t| man(p, t).is_some()).collect();
                if men.len() == 1 {
                    rows.push(at + if owned(c, men[0]) { 0 } else { 768 } + place(men[0]));
                }
            }
        }
        at += 1536;
    }
    if FACTS & facts::PUSH != 0 {
        for s in 0..64 {
            let Some((c, KNIGHT | BISHOP | ROOK | QUEEN)) = man(p, s) else { continue };
            let foe = c ^ 1;
            // From where a pawn could come to a square: one step, or two from its start.
            let comes = |to: usize| {
                let from = to as i32 - 8 * up(foe);
                let empty = |t: i32| man(p, t as usize).is_none();
                let start = if foe == WHITE { 1 } else { 6 };
                (0..64).contains(&from) && empty(to as i32)
                    && (is(from as usize, foe, PAWN)
                        || empty(from) && (from - 8 * up(foe)) / 8 == start && is((from - 8 * up(foe)) as usize, foe, PAWN))
            };
            let threat = |t: usize| attacks(p, PAWN, foe, t, s) && comes(t) && !hit(c, PAWN, t);
            if !hit(foe, PAWN, s) && (8..56).any(threat) {
                rows.push(at + place(s));
            }
        }
        at += 768;
    }
    if FACTS & facts::PASSER != 0 {
        for &(s, c) in &pawns {
            let (f, r) = (s as i32 % 8, s as i32 / 8);
            let stopped = pawns.iter().any(|&(t, d)| d != c && (t as i32 % 8 - f).abs() <= 1 && (t as i32 / 8 - r) * up(c) > 0);
            if stopped {
                continue;
            }
            let way: Vec<usize> = (1..8).map(|k| s as i32 + 8 * k * up(c)).filter(|t| (0..64).contains(t)).map(|t| t as usize).collect();
            let state = match man(p, way[0]) {
                Some((d, _)) => (d == c) as usize,
                None if way.iter().all(|&t| man(p, t).is_none() && !hit_by_any(c ^ 1, t)) => 4,
                None if hit_by_any(c ^ 1, way[0]) => 2,
                None => 3,
            };
            rows.push(at + state * 128 + side(c) * 64 + (s ^ turn));
        }
        at += 640;
    }
    if FACTS & facts::FINER != 0 {
        for s in 0..64 {
            let Some((c, PAWN | KNIGHT | BISHOP | ROOK | QUEEN)) = man(p, s) else { continue };
            let kinds = |c: usize| (0..6).filter(|&k| hit(c, k, s)).collect::<Vec<_>>();
            let (foes, friends) = (kinds(c ^ 1), kinds(c));
            let Some(&foe) = foes.first() else { continue };
            let attacker = [0, 1, 1, 2, 3, 3][foe];
            let defender = friends.first().map_or(0, |&k| [1, 2, 2, 3, 3, 3][k]);
            let state = attacker * 16 + defender * 4 + (foes.len() > 1) as usize * 2 + (friends.len() > 1) as usize;
            rows.push(at + (place(s) - side(c) * 64) * 64 + state);
        }
    }
    rows
}

/// Would a man of this kind on `from` attack `to` on an empty board? Pawns move up, kind 6 is a pawn that moves down.
fn reaches(kind: usize, from: usize, to: usize) -> bool {
    let (df, dr) = (to as i32 % 8 - from as i32 % 8, to as i32 / 8 - from as i32 / 8);
    match kind {
        _ if from == to => false,
        PAWN | 6 => df.abs() == 1 && dr == if kind == PAWN { 1 } else { -1 },
        KNIGHT => df.abs() * dr.abs() == 2,
        KING => df.abs().max(dr.abs()) == 1,
        _ => (df == 0 || dr == 0) && kind != BISHOP || df.abs() == dr.abs() && kind != ROOK,
    }
}

/// Rows of the relations in one view, square by square from their definitions in docs/RELATIONS.md.
fn plain_relations(families: &[(u32, usize)], p: &Position, persp: usize, turn: usize) -> Vec<usize> {
    let mut rows = Vec::new();
    let side = |c: usize| (c != persp) as usize;
    for &(family, first) in families {
        if family == PAIRS {
            // How many (kind, from, to) come before this one.
            static NUMBER: std::sync::LazyLock<Vec<usize>> = std::sync::LazyLock::new(|| {
                let mut n = 0;
                let one = |i: usize| {
                    let there = reaches(i / 4096, i / 64 % 64, i % 64) as usize;
                    n += there;
                    n - there
                };
                (0..7 * 4096).map(one).collect()
            });
            for (from, to) in (0..4096).map(|i| (i / 64, i % 64)) {
                let (Some((c, kind)), Some((d, target))) = (man(p, from), man(p, to)) else { continue };
                if target != KING && attacks(p, kind, c, from, to) {
                    let looker = if kind == PAWN && c != persp { 6 } else { kind };
                    rows.push(first + ((side(c) * 2 + side(d)) * 5 + target) * 3864 + NUMBER[(looker * 64 + (from ^ turn)) * 64 + (to ^ turn)]);
                }
            }
        } else if family == CONTACT {
            for (to, by, kind) in (0..64 * 12).map(|i| (i / 12, i / 6 % 2, i % 6)) {
                let Some((c, k)) = man(p, to) else { continue };
                if (0..64).any(|from| man(p, from) == Some((by, kind)) && attacks(p, kind, by, from, to)) {
                    rows.push(first + ((side(c) * 6 + k) * 64 + (to ^ turn)) * 12 + side(by) * 6 + kind);
                }
            }
        } else {
            let pawns: Vec<(usize, usize)> = (0..64).filter_map(|s| man(p, s).filter(|m| m.1 == PAWN).map(|m| (s ^ turn, side(m.0)))).collect();
            for (&(a, c), &(b, d)) in pawns.iter().flat_map(|x| pawns.iter().map(move |y| (x, y))) {
                let next = b % 8 == a % 8 + 1;
                if next || b % 8 == a % 8 && b > a {
                    rows.push(first + (c * 48 + a - 8) * 24 + next as usize * 12 + d * 6 + b / 8 - 1);
                }
            }
        }
    }
    rows
}

fn plain_eval(n: &Plain, p: &Position) -> i32 {
    let mut act = Vec::new();
    for persp in [p.stm as usize, p.stm as usize ^ 1] {
        let mut k = p.king_sq(persp);
        if persp == 1 {
            k ^= 56;
        }
        let mirror = if k & 7 >= 4 { 7 } else { 0 };
        let bucket = n.map[k ^ mirror] as usize;
        let mut acc: Vec<i32> = n.b.iter().map(|&x| x as i32).collect();
        for sq in 0..64 {
            let pc = p.board[sq];
            if pc == NO_PIECE {
                continue;
            }
            let s = if persp == 1 { sq ^ 56 } else { sq } ^ mirror;
            let enemy = (pc >> 3) as usize != persp;
            let f = bucket * 768 + if enemy { 384 } else { 0 } + (pc & 7) as usize * 64 + s;
            for j in 0..L1 {
                acc[j] += n.w[f * L1 + j] as i32;
            }
            let us = (pc >> 3) as usize;
            if let Some(kind) = least_attacker(p, sq, us ^ 1).filter(|_| SW > 0 && pc & 7 != 5) {
                let class = [0, 1, 1, 2, 3, 3][kind];
                let state = 2 * class + least_attacker(p, sq, us).is_some() as usize;
                for j in 0..SW {
                    acc[L1 - SW + j] += n.sw[(state * 768 + f % 768) * SW + j] as i32;
                }
            }
        }
        if FACTS != 0 {
            for f in plain_facts(p, persp, mirror ^ (persp * 56)) {
                for j in 0..SW {
                    acc[L1 - SW + j] += n.sw[f * SW + j] as i32;
                }
            }
        }
        for r in plain_relations(&n.families, p, persp, mirror ^ (persp * 56)) {
            acc.iter_mut().zip(&n.rel[r * L1..]).for_each(|(a, &x)| *a += x as i32);
        }
        for x in acc {
            let v = x.clamp(0, 255);
            act.push((v * v + 128) >> 8);
        }
    }
    let mut b = ((p.occ().count_ones() as usize - 2) / 4).min(7);
    if OUT_BUCKETS == 32 {
        // Eight by the number of men times four kinds of position.
        let has = |kinds: &[u8]| (0..64).any(|s| p.board[s] != NO_PIECE && kinds.contains(&(p.board[s] & 7)));
        let half = |c: usize| p.king_sq(c) as usize % 8 > 3;
        let kind = match (b >= 4, has(&[4]), has(&[3]), has(&[1, 2])) {
            (true, queens, _, _) => (if queens { 0 } else { 2 }) + (half(0) != half(1)) as usize,
            (false, true, _, _) => 0,
            (false, false, true, minor) => if minor { 2 } else { 1 },
            (false, false, false, _) => 3,
        };
        b = b * 4 + kind;
    }
    let f = &n.f[b];
    let (third, last) = f[2 * L2..].split_at(L3 * (2 * L2 + 2));
    let mut t = [0f32; 16];
    let mut x = [0f32; 32];
    for i in 0..L2 {
        let sum: i32 = (0..N).map(|j| n.w2[b][i * N + j] as i32 * act[j]).sum();
        let y = sum as f32 * f[i] + f[L2 + i];
        x[i] = y.max(0.0).min(1.0);
        x[16 + i] = (y * y).min(1.0);
    }
    if L3 > 0 {
        // In whole numbers (docs/FORMATS.md): inputs in steps of 1 / 4096, the weights of a neuron in steps of a 16383rd of its largest one. The
        // third layer's numbers go into the output first, as in the trainer.
        let (w, rest) = third.split_at(L3 * 32);
        for r in 0..L3 {
            let w = &w[32 * r..][..32];
            let step = w.iter().fold(0f64, |m, &x| m.max(x.abs() as f64)) / 16383.0;
            let sum: i64 = (0..32).filter(|_| step > 0.0).map(|j| (x[j] as f64 * 4096.0).round_ties_even() as i64 * (w[j] as f64 / step).round() as i64).sum();
            t[r % 16] += (rest[r] + sum as f32 * (step / 4096.0) as f32).max(0.0).min(1.0) * rest[L3 + r];
        }
    }
    for i in 0..2 * L2 {
        t[i % 16] += x[i] * last[i];
    }
    // Lanes are added as a binary tree: 0 with 8, 0 with 4, 0 with 2, 0 with 1.
    let e: Vec<f32> = (0..8).map(|i| t[i] + t[i + 8]).collect();
    let q: Vec<f32> = (0..4).map(|i| e[i] + e[i + 4]).collect();
    let s = (q[0] + q[2]) + (q[1] + q[3]);
    ((s + last[2 * L2]) * 400.0) as i32
}

#[test]
fn simd_and_portable_match_plain() {
    if L2 == 0 {
        return;
    }
    boje_core::attacks::init();
    if FACTS == 0 {
        return compare(0, 60, 80, &[]);
    }
    // A program with facts also plays networks that lack some of them, or all.
    // Finding the facts square by square is slow, so there are fewer games.
    compare(FACTS, 20, 80, &[]);
    compare(FACTS, 20, 63, &[]);
    // One more, and two of them do not fit into a byte any more.
    compare(FACTS, 20, 64, &[]);
    compare(0, 10, 80, &[]);
    compare(FACTS & (facts::PAWNS | facts::CHECKS | facts::PUSH | facts::FORM), 10, 63, &[]);
    if RELW > 0 {
        let (pairs, contacts, pawns) = ((PAIRS, 20 * 3864), (CONTACT, 9216), (PPAIR, 2304));
        compare(FACTS, 15, 63, &[pairs, pawns]);
        compare(FACTS, 15, 80, &[contacts, pawns]);
        compare(FACTS, 10, 63, &[pawns]);
        compare(FACTS, 10, 63, &[contacts]);
    }
}

fn compare(given: u32, games: usize, most: i32, relations: &[(u32, usize)]) {
    let mut rng = Rng(11);
    let (plain, file) = random_net(&mut rng, given, most, relations);
    nnue::set_default(nnue::load_whole(&file).unwrap());
    let mut nn = NnState::new();
    let (mut checked, mut spread) = (0, std::collections::BTreeSet::new());
    for game in 0..games {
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
                line.pop();
                nn.pop();
                p = *line.last().unwrap();
                if l.n == 0 {
                    break;
                }
                continue;
            }
            let m = l.as_slice()[rng.below(l.n)];
            nn.push(&p, m);
            p.make(m);
            line.push(p);
            // Some games leave gaps of more than eight moves.
            if if game % 4 == 1 { rng.below(14) == 0 } else { rng.below(3) != 0 } {
                let want = plain_eval(&plain, &p);
                assert_eq!(nn.evaluate(&p), want, "{}", p.fen());
                assert_eq!(nn.evaluate_plain(&p), want, "{}", p.fen());
                checked += 1;
                spread.insert(want);
            }
        }
    }
    // The outputs must not all sit in the flat parts of the clamps.
    assert!(checked > 50 * games && spread.len() > 5 * games, "{checked} {}", spread.len());
}
