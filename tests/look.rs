//! Sums kept from move to move against sums built anew, with relations between the men (kept.rs, rel.rs). The networks are made up in
//! made/mod.rs; BOJE_TESTNET may name a real one with relations, BOJE_TESTFIRST the ordinary network its cheap look must equal (else:
//! the same without relations). Nothing is tested in a program without relations: BOJE_RELW=1024 builds one that has them.
mod made;
use boje_core::facts::{in_file, FORM, PAWNS, SHELTER, STATE};
use boje_core::nnue::{Net, NnState};
use boje_core::position::Position;
use boje_core::rel::RELW;
use boje_core::search::*;
use boje_core::types::*;
use boje_core::util::Clock;
use made::*;
use std::sync::Arc;

/// The start, a middle game with everything (castling both ways, promotions, en passant soon), and endings in which kings cross the middle and pawns queen.
const STARTS: [&str; 7] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
    "8/5pk1/6p1/8/8/6P1/5PK1/3R3r w - - 0 1",
    "4k3/pppp1ppp/8/8/8/8/PPPP1PPP/4K3 w - - 0 1",
    "8/PP3k2/8/2n5/5B2/8/pp3K2/8 w - - 0 1",
    "3rk3/1P1n1p2/8/2q5/5Q2/8/1p1N1P2/3RK3 w - - 0 1",
];

/// What has happened, so that a run which has left something out cannot pass.
#[derive(Default, Debug)]
struct Seen {
    full: usize,
    cheap: usize,
    /// A full look at a place where no look has been, at a position that another place had its cheap look at.
    elsewhere: usize,
    /// Looks after more than eight moves without one.
    gaps: usize,
    /// Full looks after a cheap one, with a child of the position prepared in between: what is known about facts is the child's then.
    children: usize,
    /// Everything forgotten in the middle of a line, as at the start of a new game.
    forgotten: usize,
    castled: usize,
    en_passant: usize,
    promoted: usize,
    /// Moves of a king into the other half of the board.
    crossed: usize,
    values: std::collections::BTreeSet<i32>,
}

/// Where the rows for squares near a king begin in a file: behind the head, the men's rows and their bias, the attacked men and the pawns (facts.rs).
fn shelter(file: &[u8]) -> usize {
    let number = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());
    let (width, zones, facts) = (number(8) as usize, number(12) as usize, number(120));
    assert!(facts & SHELTER != 0);
    128 + width * (768 * zones + 2) + 64 * in_file(STATE | facts & (FORM | PAWNS))
}

/// Values by states that have kept nothing: the full look adds up all relations one by one, the cheap one is the ordinary network's evaluation.
struct Anew(NnState, NnState);

impl Anew {
    fn new(n: &'static Net, ordinary: &'static Net) -> Anew {
        let (mut full, mut cheap) = (NnState::new(), NnState::new());
        full.slow();
        full.set_net(Some(n));
        cheap.set_net(Some(ordinary));
        Anew(full, cheap)
    }
    fn value(&mut self, p: &Position, cheap: bool) -> i32 {
        let s = if cheap { &mut self.1 } else { &mut self.0 };
        s.clear_cache();
        s.reset(p);
        s.evaluate(p)
    }
}

/// Four moves after which the same position stands on the board again: a man of each side there and back.
fn there_and_back(p: &Position, rng: &mut Rng) -> Option<[Move; 4]> {
    let calm = |p: &Position, rng: &mut Rng| {
        let l = p.legal_moves();
        let l: Vec<Move> = l.as_slice().iter().copied().filter(|m| !m.is_noisy() && m.flag() == 0 && p.board[m.from()] & 7 != PAWN as u8).collect();
        (!l.is_empty()).then(|| l[rng.below(l.len())])
    };
    let a = calm(p, rng)?;
    let mut q = *p;
    q.make(a);
    let b = calm(&q, rng)?;
    let back = |m: Move| Move::new(m.to(), m.from(), 0);
    let line = [a, b, back(a), back(b)];
    let mut q = *p;
    for m in line {
        if !q.legal_moves().as_slice().contains(&m) {
            return None;
        }
        q.make(m);
    }
    (q.key == p.key).then_some(line)
}

fn walk(n: &'static Net, slow: &'static Net, ordinary: &'static Net, games: usize, rng: &mut Rng, seen: &mut Seen) {
    let mut anew = Anew::new(slow, ordinary);
    let mut s = NnState::new();
    s.set_net(Some(n));
    let two = s.two_looks();
    for game in 0..games {
        let mut p = Position::from_fen(STARTS[game % STARTS.len()]).unwrap();
        s.reset(&p);
        let mut line = vec![p];
        // In some games every position is looked at, in others one of forty.
        let every = [1, 3, 14, 40][game / STARTS.len() % 4];
        let (mut since, mut quiet) = (0, 0);
        for _ in 0..200 {
            if rng.below(150) == 0 {
                s.clear_cache();
                seen.forgotten += 1;
            }
            let l = p.legal_moves();
            if l.n == 0 || line.len() > 1 && rng.below(6) == 0 {
                for _ in 0..1 + rng.below(4) {
                    if line.len() > 1 {
                        line.pop();
                        s.pop();
                    }
                }
                p = *line.last().unwrap();
                if l.n == 0 {
                    quiet += 1;
                    if quiet > 20 {
                        break;
                    }
                }
                continue;
            }
            let mut go = |s: &mut NnState, p: &mut Position, line: &mut Vec<Position>, m: Move, seen: &mut Seen| {
                let king = p.board[m.from()] & 7 == KING as u8;
                seen.castled += (m.flag() == flag::CASTLE_K || m.flag() == flag::CASTLE_Q) as usize;
                seen.en_passant += (m.flag() == flag::EP) as usize;
                seen.promoted += m.is_promo() as usize;
                seen.crossed += (king && (m.from() ^ m.to()) & 4 != 0) as usize;
                s.push(p, m);
                p.make(m);
                line.push(*p);
                since += 1;
            };
            // The same position at another place, with nothing looked at on the way: the hash table's cheap value leads the search there.
            if two && p.checkers == 0 && line.len() < 180 && rng.below(12) == 0 {
                if let Some(four) = there_and_back(&p, rng) {
                    // Other sums than those of this position lie in the four places that come next.
                    if rng.below(2) == 0 {
                        let mut q = p;
                        let mut k = 0;
                        for _ in 0..4 {
                            let l = q.legal_moves();
                            if l.n == 0 {
                                break;
                            }
                            let m = l.as_slice()[rng.below(l.n)];
                            s.push(&q, m);
                            q.make(m);
                            k += 1;
                            if q.checkers == 0 {
                                s.evaluate(&q);
                            }
                        }
                        (0..k).for_each(|_| s.pop());
                    }
                    assert_eq!(s.first_look(&p), anew.value(&p, true), "cheap look, {}", p.fen());
                    for m in four {
                        go(&mut s, &mut p, &mut line, m, seen);
                    }
                    assert_eq!(s.second_look(&p), anew.value(&p, false), "full look, the cheap one was four moves ago, {}", p.fen());
                    seen.elsewhere += 1;
                }
            }
            // Often one of the moves that do more than carry a man to another square.
            let l = p.legal_moves();
            if l.n == 0 {
                continue;
            }
            let rare: Vec<Move> = l.as_slice().iter().copied().filter(|m| m.flag() != 0 && !(m.is_capture() && !m.is_promo() && m.flag() != flag::EP) || p.board[m.from()] & 7 == KING as u8).collect();
            let m = match l.as_slice().iter().find(|m| matches!(m.flag(), flag::EP | flag::CASTLE_K | flag::CASTLE_Q)) {
                Some(&m) if rng.below(2) == 0 => m,
                _ if !rare.is_empty() && rng.below(4) == 0 => rare[rng.below(rare.len())],
                _ => l.as_slice()[rng.below(l.n)],
            };
            go(&mut s, &mut p, &mut line, m, seen);
            if p.checkers != 0 || rng.below(every) != 0 {
                continue;
            }
            seen.gaps += (since > 8) as usize;
            since = 0;
            if rng.below(3) == 0 {
                s.prepare(&p);
            }
            // A full look, a cheap one, or first the one and then the other.
            let how = if two { rng.below(3) } else { 0 };
            if how > 0 {
                assert_eq!(s.first_look(&p), anew.value(&p, true), "cheap look, {}", p.fen());
                seen.cheap += 1;
            }
            if how == 2 && rng.below(2) == 0 {
                let l = p.legal_moves();
                if l.n > 0 {
                    let m = l.as_slice()[rng.below(l.n)];
                    let mut q = p;
                    q.make(m);
                    s.push(&p, m);
                    if q.checkers == 0 {
                        s.prepare(&q);
                        seen.children += 1;
                    }
                    s.pop();
                }
            }
            if how != 1 {
                let v = if how == 0 { s.evaluate(&p) } else { s.second_look(&p) };
                assert_eq!(v, anew.value(&p, false), "full look, {}", p.fen());
                if rng.below(8) == 0 {
                    assert_eq!(v, s.evaluate_plain(&p), "without instructions of this processor, {}", p.fen());
                }
                seen.full += 1;
                seen.values.insert(v);
            }
        }
    }
}

/// The short form of the file (BOJEREL2) is the same network: every value of random games, cheap and full looks.
#[test]
fn short_files() {
    boje_core::attacks::init();
    let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
    let mut rng = Rng(11);
    for (families, cheap) in [(&CONTACTS, true), (&TRUE_PAIRS, false)] {
        let f = related(&file, families, 3, cheap, &mut rng);
        let s = shortened(&f);
        assert!(RELW == 1024 || s.len() < f.len());
        let mut seen = Seen::default();
        walk(load(&f), load(&s), load(&file), 28, &mut rng, &mut seen);
        assert!(seen.full > 500, "{seen:?}");
    }
}

#[test]
fn from_move_to_move_and_anew() {
    boje_core::attacks::init();
    let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
    let mut rng = Rng(7);
    let plain = load(&file);
    let mut nets = vec![("contacts", related(&file, &CONTACTS, 3, true, &mut rng), plain, 280), ("pairs", related(&file, &TRUE_PAIRS, 3, true, &mut rng), plain, 280)];
    // The largest weights a file may have; and only pawn pairs, or no cheap look.
    nets.push(("contacts up to 63", related(&file, &CONTACTS, 63, true, &mut rng), plain, 56));
    nets.push(("contacts alone", related(&file, &CONTACTS[..1], 3, true, &mut rng), plain, 56));
    nets.push(("pawn pairs alone, no cheap look", related(&file, &CONTACTS[1..], 3, false, &mut rng), plain, 56));
    if let Ok(f) = std::env::var("BOJE_TESTNET") {
        let f = std::fs::read(f).unwrap();
        let end = f.windows(8).rposition(|x| x == b"BOJEREL1" || x == b"BOJEREL2").expect("no relations in BOJE_TESTNET");
        let first = std::env::var("BOJE_TESTFIRST").map_or(f[..end].to_vec(), |f| std::fs::read(f).unwrap());
        nets.push(("BOJE_TESTNET", f, load(&first), 280));
    }
    let spoil = std::env::var("BOJE_SPOIL").is_ok();
    for (name, f, plain, games) in nets {
        let mut seen = Seen::default();
        let n = load(&f);
        walk(n, if spoil { load(&spoiled(&f)) } else { n }, plain, games, &mut rng, &mut seen);
        let values = std::mem::take(&mut seen.values).len();
        println!("{name}: {seen:?}, {values} different values");
        let enough = |x: usize, of: usize| assert!(x * 280 >= of * games, "{name}: too few of something, see above");
        enough(seen.full, 6000);
        enough(values, 800);
        (enough(seen.gaps, 600), enough(seen.forgotten, 200), enough(seen.castled, 150), enough(seen.en_passant, 60), enough(seen.promoted, 300), enough(seen.crossed, 1000));
        let mut state = NnState::new();
        state.set_net(Some(n));
        if state.two_looks() {
            (enough(seen.cheap, 5000), enough(seen.elsewhere, 600), enough(seen.children, 1500));
        }
    }
}

/// The first look of a state, without a reset before it, and the first one after a change of the network: right too, whatever the slot has said until then.
#[test]
fn without_a_reset() {
    boje_core::attacks::init();
    let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
    let mut rng = Rng(4);
    let plain = load(&file);
    for (name, n) in [("ordinary", plain), ("contacts", load(&related(&file, &CONTACTS, 3, true, &mut rng))), ("pairs", load(&related(&file, &TRUE_PAIRS, 3, true, &mut rng)))] {
        let mut anew = Anew::new(n, plain);
        let mut used = NnState::new();
        let mut looked = 0;
        for fen in boje_core::bench::FENS.iter().chain(&STARTS) {
            let p = Position::from_fen(fen).unwrap();
            if p.checkers != 0 {
                continue;
            }
            for way in 0..4 {
                let mut s = NnState::new();
                s.set_net(Some(n));
                // The state that has seen other positions gets its network anew; that is all.
                used.set_net(Some(n));
                for s in [&mut s, &mut used] {
                    let v = match way {
                        0 => s.evaluate(&p),
                        1 => {
                            s.prepare(&p);
                            s.evaluate(&p)
                        }
                        2 if s.two_looks() => {
                            assert_eq!(s.first_look(&p), anew.value(&p, true), "{name}, cheap look, {fen}");
                            s.second_look(&p)
                        }
                        _ => s.second_look(&p),
                    };
                    assert_eq!(v, anew.value(&p, false), "{name}, way {way}, {fen}");
                    looked += 1;
                }
            }
        }
        println!("{name}: {looked} looks without a reset, all right");
    }
}

/// After a pass the same men stand where they stood, and the sums of the look before serve again: the same value as from nothing, and the same knowledge about
/// attacks, also if a move has been looked at or only prepared in between, or if nobody had looked before the pass.
#[test]
fn after_a_pass() {
    use boje_core::facts::{collect_plain, Attacks, Rows};
    boje_core::attacks::init();
    let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
    let mut rng = Rng(12);
    let plain = load(&file);
    for (name, families, cheap) in [("pairs", &TRUE_PAIRS, false), ("contacts", &CONTACTS, false), ("contacts with a cheap look", &CONTACTS, true)] {
        let n = load(&related(&file, families, 3, cheap, &mut rng));
        let mut anew = Anew::new(n, plain);
        let mut s = NnState::new();
        s.set_net(Some(n));
        let mut looked = [0; 5];
        for game in 0..140 {
            // Two other positions at the very same place, one after the other, without anything forgotten in between.
            for k in [1, 0] {
                let p = Position::from_fen(STARTS[(game + k) % STARTS.len()]).unwrap();
                s.reset(&p);
                assert_eq!(s.evaluate(&p), anew.value(&p, false), "{name}, after a reset, {}", p.fen());
            }
            let mut p = Position::from_fen(STARTS[game % STARTS.len()]).unwrap();
            for _ in 0..60 {
                let l = p.legal_moves();
                if l.n == 0 {
                    break;
                }
                let m = l.as_slice()[rng.below(l.n)];
                s.push(&p, m);
                p.make(m);
                if p.checkers != 0 {
                    continue;
                }
                let mut q = p;
                q.make_null();
                let how = rng.below(5);
                if how < 4 {
                    assert_eq!(s.evaluate(&p), anew.value(&p, false), "{name}, before the pass, {}", p.fen());
                }
                let l = p.legal_moves();
                match how {
                    1 => s.prepare(&q),
                    2 | 3 if l.n > 0 => {
                        let m = l.as_slice()[rng.below(l.n)];
                        let mut c = p;
                        c.make(m);
                        s.push(&p, m);
                        if c.checkers == 0 && how == 2 {
                            assert_eq!(s.evaluate(&c), anew.value(&c, false), "{name}, a move in between, {}", c.fen());
                        } else if c.checkers == 0 {
                            s.prepare(&c);
                        }
                        s.pop();
                    }
                    _ => {}
                }
                assert_eq!(s.evaluate(&q), anew.value(&q, false), "{name}, way {how}, after a pass, {}", q.fen());
                let mut want = Attacks::default();
                collect_plain::<{ boje_core::nnue::FACTS | STATE }>(&q, [0, 56], &mut Rows::new(), &mut want);
                let known = s.known(&q).expect("nothing is known about attacks after a look");
                assert!((known.by, known.line, known.diagonal, known.discover) == (want.by, want.line, want.diagonal, want.discover), "{name}, way {how}: attacks of another position, {}", q.fen());
                // The other side passes as well.
                if rng.below(3) == 0 {
                    q.make_null();
                    assert_eq!(s.evaluate(&q), anew.value(&q, false), "{name}, way {how}, after two passes, {}", q.fen());
                }
                looked[how] += 1;
            }
        }
        println!("{name}: {looked:?} looks after a pass, all right");
        assert!(looked.iter().all(|&x| x > 300), "{name}: too few");
    }
}

/// One state, one searcher, many networks: each must judge as in a program of its own.
#[test]
fn another_network() {
    with_stack(|| {
        boje_core::init();
        let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
        let mut rng = Rng(9);
        let mut nets = vec![load(&file)];
        // With other rows for facts, too: every weight of the same network a little smaller (`nothing_near` then puts other numbers into a second row).
        let mut other = file.clone();
        let end = other.len() - last_layers(&file).len();
        other[128..end].iter_mut().for_each(|x| *x = (*x as i8 / 2) as u8);
        // A knight near a king: no square attacked -50, any number of them 50. The difference does not fit into one row, so the list of rows for a
        // position is longer with this network than with the first one, and nobody may go on with the list of the other.
        let near = shelter(&file) + 64 * 10;
        for (i, x) in other[near..near + 64 * 10].iter_mut().enumerate() {
            *x = if i < 64 { -50i8 } else { 50 } as u8;
        }
        nets.push(load(&other));
        for f in [&file, &other] {
            for (families, cheap) in [(CONTACTS, true), (CONTACTS, false), (TRUE_PAIRS, true)] {
                nets.push(load(&related(f, &families, 3, cheap, &mut rng)));
            }
        }
        let mut s = NnState::new();
        let (mut looked, mut differ) = (0, 0);
        for round in 0..300 {
            let mut p = Position::from_fen(STARTS[round % STARTS.len()]).unwrap();
            for _ in 0..rng.below(30) {
                let l = p.legal_moves();
                if l.n > 0 {
                    p.make(l.as_slice()[rng.below(l.n)]);
                }
            }
            if p.checkers != 0 {
                continue;
            }
            // The same position with several networks, one after the other, and up to two moves from it; sometimes a cheap look is the last thing one of them does.
            for _ in 0..6 {
                let n = nets[rng.below(nets.len())];
                let mut alone = NnState::new();
                s.set_net(Some(n));
                alone.set_net(Some(n));
                let mut p = p;
                (s.reset(&p), alone.reset(&p));
                for _ in 0..1 + rng.below(3) {
                    if p.checkers == 0 {
                        if s.two_looks() && rng.below(2) == 0 {
                            assert_eq!(s.first_look(&p), alone.first_look(&p), "cheap look after a change of the network, {}", p.fen());
                            if rng.below(2) == 0 {
                                break;
                            }
                        }
                        let (a, b) = (s.evaluate(&p), alone.evaluate(&p));
                        assert_eq!(a, b, "after a change of the network, {}", p.fen());
                        looked += 1;
                        differ += (a != 0) as usize;
                    }
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    let m = l.as_slice()[rng.below(l.n)];
                    (s.push(&p, m), alone.push(&p, m));
                    p.make(m);
                }
            }
        }
        assert!(looked > 1500 && differ > looked / 2, "{looked} {differ}");
        // And whole searches, as in a tool that loads several networks or after the option EvalFile.
        let search = |s: &mut Searcher, n: &'static Net, p: &Position| {
            s.set_net(n);
            s.sh.tt.clear();
            s.new_game();
            s.go(p, &[p.key], &Limits { depth: 8, ..Limits::default() }, Clock::now());
            (s.nodes, s.lines[0].mv, s.lines[0].score)
        };
        let new = || {
            let mut s = Searcher::new(0, Arc::new(Shared::new(4, 1)));
            s.quiet_output = true;
            s
        };
        let mut same = new();
        for round in 0..24 {
            let p = Position::from_fen(STARTS[1 + round % (STARTS.len() - 1)]).unwrap();
            let n = nets[(round * 5 + 2) % nets.len()];
            assert_eq!(search(&mut same, n, &p), search(&mut new(), n, &p), "search after a change of the network, {}", p.fen());
        }
        println!("{looked} looks and 24 searches with {} networks in turn, each as with this network alone", nets.len());
    });
}

/// Boards full of men of any kind, one after the other without a move between them: lists of rows as no game has them, up to the longest.
#[test]
fn crowded_boards() {
    boje_core::attacks::init();
    let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
    let mut rng = Rng(12);
    let plain = load(&file);
    for (name, families) in [("contacts", CONTACTS), ("pairs", TRUE_PAIRS)] {
        let n = load(&related(&file, &families, 63, false, &mut rng));
        let (mut s, mut anew) = (NnState::new(), Anew::new(n, plain));
        s.set_net(Some(n));
        let (mut looked, mut board) = (0, 0);
        while looked < 1500 {
            board += 1;
            // Few men or many, sometimes only of the long-range kinds.
            let (men, kinds) = ([2, 6, 11, 16][rng.below(4)], if board % 3 == 0 { "qqrrbb" } else { "qrbnp" });
            let mut squares = [' '; 64];
            for c in 0..2 {
                let mut pawns = 0;
                for m in 0..men {
                    let mut kind = if m == 0 { 'k' } else { kinds.as_bytes()[rng.below(kinds.len())] as char };
                    pawns += (kind == 'p') as usize;
                    if pawns > 8 {
                        kind = 'q';
                    }
                    let free: Vec<usize> = (0..64).filter(|&s| squares[s] == ' ' && (kind != 'p' || (8..56).contains(&s))).collect();
                    squares[free[rng.below(free.len())]] = if c == 0 { kind.to_ascii_uppercase() } else { kind };
                }
            }
            let rows: Vec<String> = squares.chunks(8).rev().map(|r| r.iter().map(|&x| if x == ' ' { '1' } else { x }).collect()).collect();
            // The side that is not in check is to move, if there is one.
            for side in ["w", "b"] {
                let Ok(p) = Position::from_fen(&format!("{} {side} - - 0 1", rows.join("/"))) else { continue };
                if p.checkers == 0 {
                    s.reset(&p);
                    assert_eq!(s.evaluate(&p), anew.value(&p, false), "{name}, {}", p.fen());
                    looked += 1;
                    break;
                }
            }
        }
        println!("{name}: {looked} boards, all right, out of {board} (in the others somebody could take a king)");
    }
}

/// Training data taken from inside a search (BOJE_HARVEST) has the static value itself, not the number that the hash table keeps for a cheap look.
#[test]
fn records_without_marks() {
    with_stack(|| {
        boje_core::init();
        let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
        let mut s = Searcher::new(0, Arc::new(Shared::new(4, 1)));
        s.quiet_output = true;
        s.set_net(load(&related(&file, &CONTACTS, 3, true, &mut Rng(6))));
        let (mut records, mut most) = (0, 0);
        for fen in &STARTS[1..4] {
            let p = Position::from_fen(fen).unwrap();
            s.harvest = Some(Harvest::new(1, 5000, 7));
            s.new_game();
            s.go(&p, &[p.key], &Limits { nodes: 60_000, ..Limits::default() }, Clock::now());
            for r in &s.harvest.as_ref().unwrap().buf {
                records += 1;
                most = most.max(i16::from_le_bytes([r[26], r[27]]).unsigned_abs());
            }
        }
        assert!(records > 1000 && most as i32 <= boje_core::hce::MOST, "{records} records, a static value of {most}");
        println!("{records} records, static values up to {most}");
    });
}

/// Lists and tables rely on these limits, so nobody can set up such a position.
#[test]
fn positions_that_are_refused() {
    boje_core::attacks::init();
    for (fen, why) in [
        ("p3k3/8/8/8/8/8/PP6/4K2P w - - 0 1", "first or last rank"),
        ("4k3/8/8/8/8/8/8/P3K3 w - - 0 1", "first or last rank"),
        ("4k3/pppppppp/p7/8/8/8/8/4K3 w - - 0 1", "8 pawns"),
        ("4k3/8/8/8/8/QQQQQQQQ/QQQQQQQQ/4K3 w - - 0 1", "16 men"),
        ("8/8/8/8/8/8/8/4K3 w - - 0 1", "one king"),
    ] {
        match Position::from_fen(fen) {
            Ok(_) => panic!("accepted: {fen}"),
            Err(e) => assert!(e.contains(why), "{fen} refused, but with the words: {e}"),
        }
    }
    // The most that is allowed: 32 men, nine queens on each side.
    assert!(Position::from_fen("qqqqkqqq/rrbbnnqq/8/8/8/8/RRBBNNQQ/QQQQKQQQ w - - 0 1").is_ok());
}

/// A program that was built without relations must not play a network that has some as if it had none.
#[test]
fn relations_that_nobody_would_see() {
    let Some(file) = without_relations().filter(|_| RELW == 0) else { return };
    match boje_core::nnue::load_bytes(&related(&file, &CONTACTS[1..], 0, false, &mut Rng(1))) {
        Ok(_) => panic!("accepted"),
        Err(e) => assert!(e.contains("built without them"), "refused, but with the words: {e}"),
    }
}

/// A file that this program would misread, or read only in part, is refused with a reason.
#[test]
fn files_that_are_refused() {
    boje_core::attacks::init();
    let Some(file) = ordinary() else { return println!("NOT TESTED: a program without relations") };
    let mut rng = Rng(3);
    let mut made = |families: &[(u32, usize)], most: usize, cheap: bool| related(&file, families, most, cheap, &mut rng);
    let (contact, pawns, pairs) = (CONTACTS[0], CONTACTS[1], TRUE_PAIRS[0]);
    let kings = (boje_core::rel::KPAWN, 9216);
    for families in [&CONTACTS[..], &CONTACTS[..1], &CONTACTS[1..], &TRUE_PAIRS[..]] {
        for cheap in [false, true] {
            load(&made(families, 63, cheap));
        }
    }
    let good = made(&CONTACTS, 3, true);
    let start = file.len();
    let changed = |at: usize, x: &[u8]| {
        let mut f = good.clone();
        f[at..at + x.len()].copy_from_slice(x);
        f
    };
    let l1 = u32::from_le_bytes(file[8..12].try_into().unwrap()) as usize;
    let short = |cells: &[u8]| {
        let mut f = shortened(&good);
        f[start + 32..start + 36].copy_from_slice(cells);
        f
    };
    // The first cell of the first row for which this program has a place.
    let first = start + 32 + u32::from_le_bytes(file[8..12].try_into().unwrap()) as usize - RELW;
    let mut lowest = file.clone();
    lowest[shelter(&file) + 5] = 128;
    let cases = [
        ("-128 in a row for squares near a king", lowest, "-128"),
        ("files not mirrored", { let mut f = file.clone(); f[20] = 0; f }, "does not mirror"),
        ("no number in the last layers", { let mut f = file.clone(); let end = f.len(); f[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes()); f }, "is no number"),
        ("a king and the pawns", made(&[contact, kings], 3, true), "king and the pawns"),
        ("contact and pairs", made(&[contact, pairs], 1, true), "do not go together"),
        ("pairs and contact", made(&[pairs, pawns, contact], 1, false), "do not go together"),
        ("contact twice", made(&[contact, contact], 3, true), "do not go together"),
        ("no family", made(&[], 0, false), "0 families"),
        ("five families", made(&[pawns; 5], 0, false), "5 families"),
        ("unknown kind", made(&[(4, 9216)], 0, false), "unknown relations"),
        ("wrong number of rows", made(&[(contact.0, 9215)], 0, false), "unknown relations"),
        ("another width", changed(start + 8, &[0, 2, 0, 0]), "another width"),
        ("weight of 64", changed(first + 8, &[64]), "above 63"),
        ("weight of -128", changed(first + 8, &[128]), "above 63"),
        ("cut off in the names of the families", good[..start + 20].to_vec(), "cut off"),
        ("cut off behind the count", good[..start + 16].to_vec(), "cut off"),
        ("cut off in the head", good[..start + 12].to_vec(), "does not understand"),
        ("cut off in the rows", good[..start + 40 + 5000].to_vec(), "cut off"),
        ("cut off in the layers for the cheap look", good[..good.len() - 1].to_vec(), "cut off"),
        ("something behind the network", [&file[..], b"BOJEREL3 and more"].concat(), "does not understand"),
        ("short form, no cells", short(&0u32.to_le_bytes()), "for 0 of"),
        ("short form, more cells than there are", short(&(l1 as u32 + 1).to_le_bytes()), "cells"),
        ("short form, a row missing", shortened(&good[..good.len() - last_layers(&file).len() - 8])[..].split_last_chunk::<9>().unwrap().0.to_vec(), "cut off"),
        ("something behind the relations", [&good[..good.len() - last_layers(&file).len() - 8], b"BOJEFST2"].concat(), "does not understand"),
        ("something behind everything", [&good[..], &[0]].concat(), "does not understand"),
    ];
    // More cells see relations than this program has places for: it would leave them out without a word.
    let wide = (first > start + 32).then(|| ("relations in one more cell", changed(first - 1, &[1]), "has rows for the last"));
    for (name, f, why) in cases.into_iter().chain(wide) {
        match boje_core::nnue::load_bytes(&f) {
            Ok(_) => panic!("{name}: accepted"),
            Err(e) => assert!(e.contains(why), "{name}: refused, but with the words: {e}"),
        }
    }
}
