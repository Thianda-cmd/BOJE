//! Cost of the individual building blocks, in nanoseconds of processor time.

use crate::position::*;
use crate::types::*;
use crate::util::thread_seconds;
use std::hint::black_box;

pub fn run() {
    // Positions as they occur in games: random walks from the bench set.
    let mut rng = Rng(3);
    let mut ps = Vec::new();
    for f in crate::bench::FENS {
        for _ in 0..12 {
            let mut p = Position::from_fen(f).unwrap();
            for _ in 0..10 {
                let l = p.legal_moves();
                if l.n == 0 {
                    break;
                }
                p.make(l.as_slice()[rng.below(l.n)]);
                ps.push(p);
            }
        }
    }
    let n = ps.len();
    let first: Vec<Move> = ps.iter().map(|p| p.legal_moves().as_slice().first().copied().unwrap_or(Move::NONE)).collect();
    let time = |name: &str, f: &mut dyn FnMut(usize)| {
        // The processor clock ticks every 16 ms, so run for a good while.
        let mut reps = 0;
        let t = thread_seconds();
        while thread_seconds() - t < 0.5 {
            for _ in 0..50 {
                for i in 0..n {
                    f(i);
                }
            }
            reps += 50;
        }
        println!("{name:22} {:7.1} ns", (thread_seconds() - t) * 1e9 / (reps * n) as f64);
    };
    println!("{n} positions");
    time("copy", &mut |i| {
        black_box(ps[i]);
    });
    time("copy + make", &mut |i| {
        let mut c = ps[i];
        if first[i].is_some() {
            c.make(first[i]);
        }
        black_box(c.key);
    });
    time("node_info", &mut |i| {
        black_box(ps[i].node_info());
    });
    time("attacks, both sides", &mut |i| {
        black_box(crate::threats::attacked(&ps[i]));
    });
    if crate::nnue::FACTS != 0 {
        use crate::facts::*;
        let (mut r, mut info) = (Box::new(Rows::new()), Attacks::default());
        time("facts, both sides", &mut |i| {
            collect::<{ crate::nnue::FACTS | STATE }>(&ps[i], [0, 56], &mut r, &mut info);
            black_box(r.n);
        });
        time("the same, portable", &mut |i| {
            collect_plain::<{ crate::nnue::FACTS | STATE }>(&ps[i], [0, 56], &mut r, &mut info);
            black_box(r.n);
        });
    }
    time("the same, tables", &mut |i| {
        black_box(crate::threats::attacked_plain(&ps[i]));
    });
    time("generate captures", &mut |i| {
        let mut l = MoveList::new();
        ps[i].generate::<true, false>(&mut l);
        black_box(l.n);
    });
    time("generate quiets", &mut |i| {
        let mut l = MoveList::new();
        ps[i].generate::<false, true>(&mut l);
        black_box(l.n);
    });
    time("is_legal", &mut |i| {
        black_box(ps[i].is_legal(first[i]));
    });
    time("see_ge", &mut |i| {
        if first[i].is_some() {
            black_box(ps[i].see_ge(first[i], 0));
        }
    });
    time("hand-written eval", &mut |i| {
        black_box(crate::hce::evaluate(&ps[i]));
    });
    if crate::nnue::default_net().is_some() {
        let mut nn = crate::nnue::NnState::new();
        time("network, accumulators", &mut |i| {
            nn.reset(&ps[i]);
            black_box(&nn);
        });
        time("network, from cache", &mut |i| {
            nn.reset(&ps[i]);
            black_box(nn.evaluate(&ps[i]));
        });
        nn.reset(&ps[0]);
        time("network, one move", &mut |i| {
            if first[i].is_some() {
                nn.reset(&ps[i]);
                nn.push(&ps[i], first[i]);
                let mut c = ps[i];
                c.make(first[i]);
                black_box(nn.evaluate(&c));
                nn.pop();
            }
        });
    }
}
