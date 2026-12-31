//! UCI protocol and thread pool.

use crate::nnue;
use crate::params;
use crate::position::*;
use crate::search::*;
use crate::style;
use crate::tt::TT;
use crate::types::*;
use crate::util::Clock;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The processors that this code was compiled for. In the program for every PC (folder everybody)
/// it is the name of the part.
pub const BUILT_FOR: &str = if cfg!(all(target_feature = "avx512vbmi", target_feature = "avx512vnni")) {
    "avx512"
} else if cfg!(target_feature = "avx2") {
    "avx2"
} else if cfg!(target_feature = "sse4.2") {
    "sse4"
} else {
    "plain"
};

const STACK: usize = 32 << 20;

/// What the helpers have to search.
struct Task {
    number: u64,
    p: Position,
    keys: Vec<u64>,
    lim: Limits,
    start: Clock,
}

/// Where the helpers wait between two searches.
#[derive(Default)]
struct Bell {
    /// The latest task, and whether to go home.
    order: Mutex<(Option<Arc<Task>>, bool)>,
    ring: Condvar,
}

struct Helper {
    /// Locked by its thread during a search.
    s: Arc<Mutex<Searcher>>,
    thread: Option<JoinHandle<()>>,
}

/// The searchers of all threads. The main one works on the thread that calls `go`. Every
/// helper keeps a thread of its own that sleeps between the searches: on a busy computer a new
/// thread often begins only after a quick search is over, a sleeping one is awake at once.
pub struct Pool {
    pub main: Searcher,
    helpers: Vec<Helper>,
    bell: Arc<Bell>,
}

impl Pool {
    pub fn new(sh: &Arc<Shared>, n: usize) -> Pool {
        let bell = Arc::new(Bell::default());
        let helpers = (1..n)
            .map(|i| {
                let s = Arc::new(Mutex::new(Searcher::new(i, sh.clone())));
                let (b, mine) = (bell.clone(), s.clone());
                let t = thread::Builder::new().stack_size(STACK).spawn(move || Pool::serve(&b, &mine));
                Helper { s, thread: Some(t.expect("cannot start a search thread")) }
            })
            .collect();
        Pool { main: Searcher::new(0, sh.clone()), helpers, bell }
    }

    /// The life of a helper.
    fn serve(bell: &Bell, s: &Mutex<Searcher>) {
        let mut last = 0;
        loop {
            let mut order = bell.order.lock().unwrap();
            let t = loop {
                match &*order {
                    (_, true) => return,
                    (Some(t), _) if t.number != last => break t.clone(),
                    _ => order = bell.ring.wait(order).unwrap(),
                }
            };
            drop(order);
            last = t.number;
            let mut s = s.lock().unwrap();
            // Too late to be of use?
            if s.sh.is_on(t.number) {
                s.number = t.number;
                s.go(&t.p, &t.keys, &t.lim, t.start);
            }
        }
    }

    /// Do something to every searcher. Waits for helpers that have not noticed yet that the
    /// last search is over.
    pub fn each(&mut self, mut f: impl FnMut(&mut Searcher)) {
        f(&mut self.main);
        for h in &self.helpers {
            f(&mut h.s.lock().unwrap());
        }
    }

    /// Run a search on all threads. Returns best move and ponder move.
    pub fn go(&mut self, p: &Position, keys: &[u64], lim: &Limits, start: Clock) -> (Move, Move) {
        let sh = self.main.sh.clone();
        sh.tt.new_search();
        for c in &sh.counters {
            c.0.store(0, Relaxed);
        }
        let number = sh.number.fetch_add(1, Relaxed) + 1;
        self.main.number = number;
        if !self.helpers.is_empty() {
            let t = Task { number, p: *p, keys: keys.to_vec(), lim: lim.clone(), start };
            self.bell.order.lock().unwrap().0 = Some(Arc::new(t));
            self.bell.ring.notify_all();
        }
        self.main.go(p, keys, lim, start);
        // The protocol forbids answering before `stop` or `ponderhit` here.
        while (lim.infinite || sh.pondering.load(Relaxed)) && !sh.stop.load(Relaxed) {
            thread::sleep(Duration::from_millis(1));
        }
        // The helpers notice this by themselves. Nobody waits for them: on a busy computer one
        // may have to queue for the processor only to find out that it should stop.
        sh.stop.store(true, Relaxed);
        match self.main.lines.first() {
            Some(l) => (l.mv, l.pv.get(1).copied().unwrap_or(Move::NONE)),
            None => (Move::NONE, Move::NONE),
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.main.sh.stop.store(true, Relaxed);
        self.bell.order.lock().unwrap().1 = true;
        self.bell.ring.notify_all();
        for h in &mut self.helpers {
            let _ = h.thread.take().unwrap().join();
        }
    }
}

/// Flags that belong to no search, with next to no hash table.
fn nobody() -> Arc<Shared> {
    Arc::new(Shared::with_tt(TT::with_bytes(0), 1))
}

struct Uci {
    pos: Position,
    keys: Vec<u64>,
    hash: usize,
    threads: usize,
    sh: Arc<Shared>,
    pool: Pool,
    tune: bool,
}

/// Two identical threads take turns. Whoever holds `input` reads commands. The
/// thread that reads `go` hands over the reading and searches at once itself,
/// so a move never waits for the system to wake up another thread.
struct Ctx {
    input: Mutex<()>,
    engine: Mutex<Uci>,
    /// The flags of the current search, reachable while it holds `engine`. Between two searches
    /// those of `idle`: a hash table that is replaced must not be kept alive from here.
    live: Mutex<Arc<Shared>>,
    idle: Arc<Shared>,
    /// The search has no end of its own: `stop` must come, or something else that ends it.
    endless: AtomicBool,
    /// Nor will it have one when the opponent has played the move that BOJE ponders about.
    open: AtomicBool,
}

pub fn run() {
    let sh = Arc::new(Shared::new(16, 1));
    let pos = Position::start();
    let tune = std::env::var("BOJE_TUNE").is_ok_and(|v| v == "1");
    let u = Uci { keys: vec![pos.key], pos, hash: 16, threads: 1, pool: Pool::new(&sh, 1), sh, tune };
    let idle = nobody();
    let ctx = Ctx { input: Mutex::new(()), engine: Mutex::new(u), live: Mutex::new(idle.clone()), idle, endless: AtomicBool::new(false), open: AtomicBool::new(false) };
    thread::scope(|sc| {
        for _ in 0..2 {
            thread::Builder::new().stack_size(STACK).spawn_scoped(sc, || listen(&ctx)).expect("cannot start a thread");
        }
    });
}

fn listen(ctx: &Ctx) {
    let mut bytes = Vec::new();
    loop {
        let role = ctx.input.lock().unwrap();
        bytes.clear();
        // Bytes, not text: many Windows programs do not write UTF-8, and one letter of a folder's name
        // must not look like the end of the input.
        let n = std::io::stdin().lock().read_until(b'\n', &mut bytes).unwrap_or(0);
        let line = String::from_utf8_lossy(&bytes);
        let now = Clock::now();
        let halt = || {
            let live = ctx.live.lock().unwrap();
            live.pondering.store(false, Relaxed);
            live.stop.store(true, Relaxed);
        };
        // For all that belongs between two searches. An endless one is over when such a command comes: the
        // next line is read only after this one, so nobody would ever see its `stop`.
        let leisure = || {
            if ctx.endless.load(Relaxed) {
                halt();
            }
            ctx.engine.lock().unwrap()
        };
        if n == 0 {
            // Input closed. Let a limited search finish and answer.
            if ctx.endless.load(Relaxed) {
                halt();
            }
            let _done = ctx.engine.lock().unwrap();
            std::process::exit(0);
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.first().copied() {
            None => {}
            Some("isready") => println!("readyok"),
            Some("stop") => halt(),
            Some("ponderhit") => {
                ctx.live.lock().unwrap().pondering.store(false, Relaxed);
                ctx.endless.store(ctx.open.load(Relaxed), Relaxed);
            }
            Some("quit") => {
                halt();
                let _done = ctx.engine.lock().unwrap();
                std::process::exit(0);
            }
            Some("go") if w.get(1) != Some(&"perft") => {
                let mut u = leisure();
                let lim = u.limits(&w[1..]);
                // Arm the flags before anyone else can read a `stop`.
                u.sh.stop.store(false, Relaxed);
                u.sh.pondering.store(lim.ponder, Relaxed);
                let open = lim.is_open(u.pos.stm as usize);
                ctx.open.store(open, Relaxed);
                ctx.endless.store(open || lim.ponder, Relaxed);
                *ctx.live.lock().unwrap() = u.sh.clone();
                drop(role);
                let (p, keys) = (u.pos, std::mem::take(&mut u.keys));
                let (m, pm) = u.pool.go(&p, &keys, &lim, now);
                u.keys = keys;
                *ctx.live.lock().unwrap() = ctx.idle.clone();
                if pm.is_some() {
                    println!("bestmove {} ponder {}", m.uci(), pm.uci());
                } else {
                    println!("bestmove {}", m.uci());
                }
            }
            Some("uci" | "ucinewgame" | "position" | "go" | "setoption" | "eval" | "d") => leisure().command(&w),
            // "debug" and words that nobody knows may come at any time and disturb nothing.
            Some(_) => {}
        }
        let _ = std::io::stdout().flush();
    }
}

impl Uci {
    /// Everything that needs the engine to be idle.
    fn command(&mut self, w: &[&str]) {
        match w[0] {
            "uci" => {
                println!("id name BOJE {VERSION}");
                println!("id author Mikolaj Boje and Claude");
                println!("option name Hash type spin default 16 min 1 max 65536");
                println!("option name Threads type spin default 1 min 1 max 256");
                println!("option name MultiPV type spin default 1 min 1 max 218");
                println!("option name Ponder type check default false");
                println!("option name Move Overhead type spin default 20 min 0 max 5000");
                println!("option name Clear Hash type button");
                println!("option name EvalFile type string default <embedded>");
                println!("option name Style type combo default Normal var Normal var Aggressive");
                if self.tune {
                    for (n, d, lo, hi) in params::INFO {
                        println!("option name {n} type spin default {d} min {lo} max {hi}");
                    }
                }
                if let Some(s) = nnue::default_net().and_then(|n| n.about()) {
                    println!("info string {s}");
                }
                println!("info string code for {BUILT_FOR} processors");
                println!("uciok");
            }
            "ucinewgame" => self.forget(),
            "position" => {
                if let Err(e) = self.position(&w[1..]) {
                    println!("info string {e}");
                }
            }
            "go" => {
                let d = w.get(2).and_then(|x| x.parse().ok()).unwrap_or(5);
                let mut total = 0;
                for &m in self.pos.legal_moves().as_slice() {
                    let mut c = self.pos;
                    c.make(m);
                    let n = if d > 1 { c.perft(d - 1) } else { 1 };
                    total += n;
                    println!("{}: {n}", m.uci());
                }
                println!("nodes {total}");
            }
            "setoption" => self.option(&w[1..]),
            "eval" => println!("{}", self.pool.main.static_eval(&self.pos)),
            "d" => println!("{}", self.pos.fen()),
            _ => {}
        }
    }

    fn position(&mut self, w: &[&str]) -> Result<(), String> {
        let mi = w.iter().position(|&x| x == "moves").unwrap_or(w.len());
        let mut p = match w.first() {
            Some(&"startpos") => Position::start(),
            Some(&"fen") => Position::from_fen(&w[1..mi].join(" "))?,
            _ => return Err("position needs startpos or fen".into()),
        };
        let mut keys = vec![p.key];
        for m in w.iter().skip(mi + 1) {
            let mv = p.parse_move(m).ok_or_else(|| format!("illegal move {m} in {}", p.fen()))?;
            p.make(mv);
            keys.push(p.key);
        }
        self.pos = p;
        self.keys = keys;
        Ok(())
    }

    fn limits(&self, w: &[&str]) -> Limits {
        let mut l = Limits::default();
        let mut i = 0;
        let num = |i: usize| w.get(i + 1).and_then(|x| x.parse::<i64>().ok()).unwrap_or(0).max(0) as u64;
        // Some programs send a zero for what they do not limit. Taken as a number, "movestogo 0" would
        // cost nine tenths of the clock.
        let some = |i: usize| Some(num(i)).filter(|&n| n > 0);
        while i < w.len() {
            match w[i] {
                "wtime" => l.time[0] = Some(num(i)),
                "btime" => l.time[1] = Some(num(i)),
                "winc" => l.inc[0] = num(i),
                "binc" => l.inc[1] = num(i),
                "movestogo" => l.movestogo = some(i),
                "movetime" => l.movetime = some(i),
                "depth" => l.depth = some(i).map_or(l.depth, |d| d.min(MAX_PLY as u64 - 1) as i32),
                "nodes" => l.nodes = some(i).unwrap_or(l.nodes),
                "infinite" => l.infinite = true,
                "ponder" => l.ponder = true,
                "searchmoves" => {
                    while i + 1 < w.len() {
                        match self.pos.parse_move(w[i + 1]) {
                            Some(m) => l.searchmoves.push(m),
                            None => break,
                        }
                        i += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        l
    }

    fn forget(&mut self) {
        self.sh.tt.clear();
        self.pool.each(|s| s.new_game());
    }

    fn rebuild(&mut self) {
        let old = &self.pool.main;
        let (p, mpv, ovh, hands) = (old.p.clone(), old.multipv, old.overhead, old.force_hce);
        // The old hash table goes first: two of them may be more memory than there is.
        self.sh = nobody();
        self.pool = Pool::new(&self.sh, 1);
        self.sh = Arc::new(Shared::with_tt(TT::new(self.hash), self.threads));
        self.pool = Pool::new(&self.sh, self.threads);
        self.pool.each(|s| {
            s.p = p.clone();
            s.multipv = mpv;
            s.overhead = ovh;
            s.force_hce = hands;
            s.params_changed();
        });
    }

    fn option(&mut self, w: &[&str]) {
        let vi = w.iter().position(|&x| x == "value").unwrap_or(w.len());
        if w.first() != Some(&"name") {
            return;
        }
        let name = w[1..vi].join(" ");
        let val = w.get(vi + 1..).map(|v| v.join(" ")).unwrap_or_default();
        let int = val.parse::<i64>();
        match (name.to_ascii_lowercase().as_str(), int) {
            ("hash", Ok(v)) => {
                self.hash = v.clamp(1, 65536) as usize;
                self.rebuild();
            }
            ("threads", Ok(v)) => {
                self.threads = v.clamp(1, 256) as usize;
                self.rebuild();
            }
            ("multipv", Ok(v)) => self.pool.each(|s| s.multipv = v.clamp(1, 218) as usize),
            ("moveoverhead" | "move overhead", Ok(v)) => self.pool.each(|s| s.overhead = v.clamp(0, 5000) as u64),
            ("clear hash", _) => self.forget(),
            ("ponder", _) => {}
            ("style", _) => {
                let on = val.eq_ignore_ascii_case("aggressive");
                self.pool.each(|s| {
                    for &(k, v) in style::AGGRESSIVE {
                        s.p.set(k, if on { v } else { 0 });
                    }
                    s.params_changed();
                });
            }
            ("evalfile", _) => {
                if val.is_empty() || val == "<embedded>" {
                    return;
                }
                // BOJE as it was before it learned: every rule written by hand.
                let hands = val == "<hand-written>";
                self.pool.each(|s| s.force_hce = hands);
                if hands {
                    self.sh.tt.clear();
                    return;
                }
                match nnue::load_file(&val) {
                    Ok(n) => {
                        nnue::set_default(n);
                        self.sh.tt.clear();
                        self.pool.each(|s| s.set_net(n));
                        println!("info string network loaded: {val}");
                        if let Some(s) = n.about() {
                            println!("info string {s}");
                        }
                    }
                    Err(e) => println!("info string network NOT loaded: {e}"),
                }
            }
            (_, Ok(v)) => {
                let mut ok = true;
                self.pool.each(|s| {
                    ok &= s.p.set(&name, v as i32);
                    s.params_changed();
                });
                if !ok {
                    println!("info string unknown option {name}");
                }
            }
            _ => println!("info string unknown option {name}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> Uci {
        crate::init();
        let (sh, pos) = (nobody(), Position::start());
        Uci { keys: vec![pos.key], pos, hash: 1, threads: 1, pool: Pool::new(&sh, 1), sh, tune: false }
    }

    /// Taken as a number, "movestogo 0" would spend 54 of 60 seconds on one move.
    #[test]
    fn zero_means_not_given() {
        let w = "wtime 60000 btime 50000 winc 600 binc 500 movestogo 0 movetime 0 depth 0 nodes 0";
        let (l, d) = (engine().limits(&w.split(' ').collect::<Vec<_>>()), Limits::default());
        assert!(l.movestogo.is_none() && l.movetime.is_none() && l.depth == d.depth && l.nodes == d.nodes);
        assert!(l.time == [Some(60000), Some(50000)] && l.inc == [600, 500]);
    }
}
