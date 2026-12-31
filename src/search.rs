//! Principal variation search with iterative deepening. The order of its steps and
//! most of their rules follow Stockfish (16 to 17.1) and engines of its school, as
//! the AI that wrote this remembered them; the wording and today's numbers are
//! BOJE's own. See "Thanks" in the README.

use crate::hce;
use crate::history::*;
use crate::neighbour::Core;
use crate::nnue::{Net, NnState};
use crate::params::{self, Tuned};
use crate::picker::*;
use crate::position::*;
use crate::rel::RELW;
use crate::tt::{self, TT};
use crate::types::*;
use crate::util::{zeroed_box, Clock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

const OFF: usize = 8;
/// May a thread that has its core to itself work ahead while the hash table answers? The table is
/// far larger than any cache, so each look costs some hundred cycles. This pays only where vectors
/// make the work ahead cheap.
const AHEAD: bool = cfg!(target_feature = "avx512f");

/// Diagnostic counters, compiled in with `--features stats`.
#[cfg(feature = "stats")]
pub static STATS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
#[cfg(feature = "stats")]
pub const STAT_NAMES: [&str; 32] = [
    "main nodes", "qs nodes", "tt cutoffs", "razor try", "razor ok", "rfp cut", "null try", "null ok",
    "probcut ok", "cut nodes", "cut on 1st", "cut idx sum", "cut by quiet", "lmr searches", "lmr fail high",
    "lmr full ok", "se tries", "se ext", "se double", "se multicut", "se negative", "lmp skips", "fut skips",
    "hist skips", "see skips", "hash move miss", "qs standpat", "static evals", "cut 1st no tt", "cuts no tt",
    "lmr sum r", "all nodes",
];
macro_rules! stat {
    ($i:expr) => {
        #[cfg(feature = "stats")]
        STATS[$i].fetch_add(1, Relaxed);
    };
    ($i:expr, $n:expr) => {
        #[cfg(feature = "stats")]
        STATS[$i].fetch_add($n as u64, Relaxed);
    };
}

#[derive(Clone)]
pub struct Limits {
    pub depth: i32,
    pub nodes: u64,
    /// Stop between iterations once this many nodes are used (self-play data).
    pub soft_nodes: u64,
    pub movetime: Option<u64>,
    pub time: [Option<u64>; 2],
    pub inc: [u64; 2],
    pub movestogo: Option<u64>,
    pub infinite: bool,
    pub ponder: bool,
    pub searchmoves: Vec<Move>,
    /// A clock that counts positions, for tests: so many of them are a millisecond; 0 = the real clock.
    pub per_ms: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            depth: MAX_PLY as i32 - 1,
            nodes: u64::MAX,
            soft_nodes: u64::MAX,
            movetime: None,
            time: [None; 2],
            inc: [0; 2],
            movestogo: None,
            infinite: false,
            ponder: false,
            searchmoves: Vec::new(),
            per_ms: 0,
        }
    }
}

impl Limits {
    /// Nothing ends such a search but the user: no clock, no number of positions, and a depth that nobody reaches.
    pub fn is_open(&self, side: usize) -> bool {
        let limited = self.nodes < u64::MAX || self.soft_nodes < u64::MAX || self.movetime.is_some() || self.time[side].is_some();
        self.infinite || !limited && self.depth > 60
    }
}

#[repr(align(64))]
pub struct Counter(pub AtomicU64);

/// State shared by all search threads.
pub struct Shared {
    pub tt: TT,
    pub stop: AtomicBool,
    pub pondering: AtomicBool,
    /// Which search is running: a helper that comes late or still works on an earlier one
    /// finds out by this.
    pub number: AtomicU64,
    pub counters: Vec<Counter>,
}

impl Shared {
    pub fn new(mb: usize, threads: usize) -> Shared {
        Shared::with_tt(TT::new(mb), threads)
    }
    pub fn with_tt(tt: TT, threads: usize) -> Shared {
        Shared {
            tt,
            stop: AtomicBool::new(false),
            pondering: AtomicBool::new(false),
            number: AtomicU64::new(0),
            counters: (0..threads.max(1)).map(|_| Counter(AtomicU64::new(0))).collect(),
        }
    }
    /// Is search `number` still going on?
    #[inline(always)]
    pub fn is_on(&self, number: u64) -> bool {
        !self.stop.load(Relaxed) && self.number.load(Relaxed) == number
    }
    pub fn total_nodes(&self) -> u64 {
        self.counters.iter().map(|c| c.0.load(Relaxed)).sum()
    }
}

#[derive(Clone, Copy)]
struct Ss {
    /// Corrected static evaluation, NO_EVAL in check.
    eval: i32,
    mv: Move,
    pc: usize,
    excluded: Move,
    killer: Move,
    cutoffs: i32,
    /// Plies by which the move being searched here is currently reduced.
    reduction: i32,
    quiet: bool,
    /// The hash table did not know this position. Then it seldom knows the next one, which will
    /// need an evaluation: near the leaves (depth 0 and 1) in 83 to 99% of all cases, deeper in
    /// 48 to 97%. After a known position it is 6 to 62%.
    new: bool,
    /// Were the origin and target of the move attacked?
    danger: (bool, bool),
    exts: i32,
    /// Is this node on, or was it once on, the principal variation?
    tt_pv: bool,
    /// The move being searched here: its number, its victim, its history if it is quiet.
    mc: i32,
    victim: u8,
    record: i32,
}

const SS0: Ss = Ss {
    eval: NO_EVAL,
    mv: Move::NONE,
    pc: NO_PC,
    excluded: Move::NONE,
    killer: Move::NONE,
    cutoffs: 0,
    reduction: 0,
    quiet: false,
    new: false,
    danger: (false, false),
    exts: 0,
    tt_pv: false,
    mc: 0,
    victim: 7,
    record: 0,
};

#[derive(Clone, Default)]
pub struct Line {
    pub mv: Move,
    pub score: i32,
    pub depth: i32,
    pub pv: Vec<Move>,
}

/// Keeps a uniform random sample of the interior nodes of a search as extra
/// training positions. Their scores are often only bounds, which is recorded.
pub struct Harvest {
    pub min_depth: i32,
    pub keep: usize,
    pub rng: Rng,
    seen: u64,
    pub buf: Vec<[u8; crate::position::REC]>,
}

impl Harvest {
    pub fn new(min_depth: i32, keep: usize, seed: u64) -> Harvest {
        Harvest { min_depth, keep, rng: Rng(seed), seen: 0, buf: Vec::with_capacity(keep) }
    }
    pub fn start(&mut self) {
        self.seen = 0;
        self.buf.clear();
    }
    fn offer(&mut self, p: &Position, score: i32, raw: i32, bound: u8, depth: i32) {
        self.seen += 1;
        let i = if self.buf.len() < self.keep { self.buf.len() } else { self.rng.below(self.seen as usize) };
        if i >= self.keep {
            return;
        }
        let b = if bound == tt::EXACT { 0u8 } else if bound == tt::LOWER { 1 } else { 2 };
        let r = crate::position::encode(p, score, raw, 8 | b << 4, depth);
        if i == self.buf.len() {
            self.buf.push(r);
        } else {
            self.buf[i] = r;
        }
    }
}

/// SET is 0, or the number of the known set of parameters (`params::KNOWN`) that this
/// searcher was compiled for. Everybody else sees `Searcher<0>`; `go` changes the view.
/// The memory layout is fixed (`repr(C)`) so that it is the same for every SET.
#[repr(C)]
pub struct Searcher<const SET: usize = 0> {
    pub harvest: Option<Harvest>,
    /// Use the hand-written evaluation even if a network is loaded.
    pub force_hce: bool,
    /// A playing style is switched on; it favours the side to move at the root.
    styled: bool,
    /// Nothing has been searched yet in this game: the records of the moves still have to get the values with which a game begins.
    fresh: bool,
    root_stm: usize,
    last_root_stm: usize,
    pub id: usize,
    pub sh: Arc<Shared>,
    /// The search this one takes part in, see `Shared::number`.
    pub number: u64,
    pub p: Tuned<SET>,
    pub hist: Box<Hist>,
    pub(crate) nn: NnState,
    /// Hash keys of the game and the current line; the last one is the current
    /// position.
    pub keys: Vec<u64>,
    ss: Box<[Ss; MAX_PLY + 2 * OFF]>,
    pv: Box<[[Move; MAX_PLY + 2]; MAX_PLY + 2]>,
    pv_len: Box<[usize; MAX_PLY + 2]>,
    lmr: Box<[[[i32; 64]; 64]; 2]>,
    cw: [i32; 5],

    pub nodes: u64,
    /// For tests/tree.rs: a number made from all positions visited, in their order.
    #[cfg(any(feature = "same", feature = "check"))]
    pub trail: u64,
    seldepth: usize,
    cur_depth: i32,
    stopped: bool,
    nmp_min: usize,
    /// The position we expect at our next move: after our move and the reply we foresee. 0 = nothing.
    expect: u64,
    pub lim: Limits,
    start: Clock,
    soft_ms: f64,
    hard_ms: f64,
    pub overhead: u64,
    root_moves: Vec<Move>,
    root_skip: Vec<Move>,
    root_hint: Move,
    root_best: Move,
    root_score: i32,
    /// Width of the window at the root.
    root_delta: i32,
    root_nodes: Box<[u64; 4096]>,
    pub multipv: usize,
    pub lines: Vec<Line>,
    pub quiet_output: bool,
    /// Whether this thread has its processor core to itself.
    pub core: Core,
}

#[inline(always)]
fn to_tt(v: i32, ply: usize) -> i32 {
    if v >= MATE_BOUND {
        v + ply as i32
    } else if v <= -MATE_BOUND {
        v - ply as i32
    } else {
        v
    }
}

#[inline(always)]
fn from_tt(v: i32, ply: usize) -> i32 {
    if v >= MATE_BOUND {
        v - ply as i32
    } else if v <= -MATE_BOUND {
        v + ply as i32
    } else {
        v
    }
}

impl Searcher {
    pub fn new(id: usize, sh: Arc<Shared>) -> Searcher {
        let mut s = Searcher {
            harvest: None,
            force_hce: false,
            styled: false,
            fresh: true,
            root_stm: 0,
            last_root_stm: 2,
            id,
            sh,
            number: 0,
            p: Tuned::default(),
            hist: zeroed_box(),
            nn: NnState::new(),
            keys: Vec::with_capacity(1024),
            ss: Box::new([SS0; MAX_PLY + 2 * OFF]),
            pv: zeroed_box(),
            pv_len: zeroed_box(),
            lmr: zeroed_box(),
            cw: [0; 5],
            nodes: 0,
            #[cfg(any(feature = "same", feature = "check"))]
            trail: 0,
            seldepth: 0,
            cur_depth: 1,
            stopped: false,
            nmp_min: 0,
            expect: 0,
            lim: Limits::default(),
            start: Clock::now(),
            soft_ms: f64::MAX,
            hard_ms: f64::MAX,
            overhead: 20,
            root_moves: Vec::new(),
            root_skip: Vec::new(),
            root_hint: Move::NONE,
            root_best: Move::NONE,
            root_score: 0,
            root_delta: 1,
            root_nodes: zeroed_box(),
            multipv: 1,
            lines: Vec::new(),
            quiet_output: false,
            core: Core::new(),
        };
        s.params_changed();
        s
    }

    /// Search from `p`. `keys` must hold the hash keys of the game so far, the
    /// last one being `p.key`. Fills `self.lines`.
    ///
    /// `think` does the work. If the parameters are a known set, the version of it runs
    /// that was compiled with their values.
    pub fn go(&mut self, p: &Position, keys: &[u64], lim: &Limits, start: Clock) {
        const _: () = assert!(params::KNOWN_SETS == 3);
        match params::known_set(&self.p) {
            1 => self.knowing::<1>().think(p, keys, lim, start),
            2 => self.knowing::<2>().think(p, keys, lim, start),
            3 => self.knowing::<3>().think(p, keys, lim, start),
            _ => self.think(p, keys, lim, start),
        }
    }

    /// This searcher as one that was compiled for the known set of parameters SET.
    fn knowing<const SET: usize>(&mut self) -> &mut Searcher<SET> {
        assert!(*self.p == params::KNOWN[SET - 1]);
        // SAFETY: `Searcher<0>` and `Searcher<SET>` are the same struct with the same
        // layout: both are repr(C) with the same fields, and `Tuned` is transparent over
        // `Params` for every SET. SET only chooses the code that reads the parameters,
        // and that code reads the very values that are stored (checked above).
        unsafe { &mut *(self as *mut Searcher as *mut Searcher<SET>) }
    }
}

impl<const SET: usize> Searcher<SET> {
    /// Rebuild everything derived from the parameters.
    pub fn params_changed(&mut self) {
        let p = &self.p;
        for d in 1..64 {
            for m in 1..64 {
                let x = (d as f64).ln() * (m as f64).ln();
                self.lmr[0][d][m] = p.lmr_n_base + (p.lmr_n_mul as f64 * x) as i32;
                self.lmr[1][d][m] =
                    p.lmr_q_base + (p.lmr_q_mul as f64 * x) as i32 + (p.lmr_q_m as f64 * (m as f64).ln()) as i32;
            }
        }
        self.cw = [p.cor_pawn, p.cor_np, p.cor_minor, p.cor_major, p.cor_cont];
        self.styled = p.agg_king != 0 || p.agg_keep != 0 || p.agg_sac != 0;
    }

    pub fn new_game(&mut self) {
        self.hist = zeroed_box();
        self.fresh = true;
        self.nn.clear_cache();
        self.expect = 0;
    }

    pub fn set_net(&mut self, n: &'static Net) {
        self.nn.set_net(Some(n));
    }

    /// Raw static evaluation, side to move's view.
    #[inline(always)]
    fn evaluate(&mut self, p: &Position) -> i32 {
        if p.colors[0].count_ones() == 1 || p.colors[1].count_ones() == 1 {
            if let Some(v) = hce::lone_king(p) {
                return v;
            }
        }
        let mut v = if self.nn.active() && !self.force_hce { self.nn.evaluate(p) } else { hce::evaluate(p) };
        #[cfg(feature = "check")]
        if self.nn.active() && !self.force_hce {
            crate::check::look(&self.nn, p, false, v);
        }
        if self.styled {
            let b = crate::style::bonus(p, self.root_stm, self.p.agg_king, self.p.agg_keep, self.p.agg_sac);
            v += if p.stm as usize == self.root_stm { b } else { -b };
        }
        v.clamp(-hce::KNOWN + 1, hce::KNOWN - 1)
    }

    /// Does a cheap look without the relations between the men come first, and is it the network's word alone?
    #[inline(always)]
    fn two_looks(&self, p: &Position) -> bool {
        self.nn.two_looks() && !self.force_hce && !self.styled && p.colors[0].count_ones() > 1 && p.colors[1].count_ones() > 1
    }

    /// The value of a cheap look, with its mark (tt.rs).
    fn cheap_look(&mut self, p: &Position) -> i32 {
        let v = self.nn.first_look(p);
        #[cfg(feature = "check")]
        crate::check::look(&self.nn, p, true, v);
        tt::mark(v.clamp(-hce::KNOWN + 1, hce::KNOWN - 1))
    }

    /// The raw evaluation after the full look, if that is needed: a cheap one is enough if its value lies further than `margin`
    /// outside the window. `known`: what the hash table has, `corr`: the learned correction.
    #[inline(always)]
    fn full_if_needed(&mut self, p: &Position, known: i32, raw: i32, corr: i32, (alpha, beta): (i32, i32), margin: i32) -> i32 {
        let (first, cheap) = tt::unmark(raw);
        #[cfg(feature = "check")]
        if known == NO_EVAL {
            crate::check::note(p, cheap, first);
        } else if !self.force_hce && !self.styled {
            crate::check::from_table(&self.nn, p, cheap, first);
        }
        if !cheap {
            return raw;
        }
        let stat = self.adjust(first, corr, p);
        if stat - margin >= beta || stat + margin <= alpha {
            return raw;
        }
        let v = self.evaluate(p);
        #[cfg(feature = "check")]
        crate::check::note(p, false, v);
        #[cfg(feature = "same")]
        let v = if known != NO_EVAL { crate::check::believe(&self.nn, p, first, v) } else { v };
        if known != NO_EVAL {
            self.sh.tt.full_look(p.key, v);
        }
        v
    }

    /// `Position::node_info`, using what the evaluation has already found out.
    #[inline(always)]
    fn node_info(&self, p: &Position) -> NodeInfo {
        if let Some(a) = self.nn.known(p) {
            return p.node_info_known(a);
        }
        match self.nn.enemy_attacks(p) {
            Some(a) => p.node_info_from(a),
            None => p.node_info(),
        }
    }

    pub fn static_eval(&mut self, p: &Position) -> i32 {
        self.nn.reset(p);
        self.evaluate(p)
    }

    #[inline(always)]
    fn adjust(&self, raw: i32, corr: i32, p: &Position) -> i32 {
        // Fade towards a draw as the fifty-move counter runs.
        // Pawns count little, pieces a lot: attacks need them.
        // What is won by rule stays won; only the details fade.
        let known = raw / hce::KNOWN * hce::KNOWN;
        let mut v = (raw - known) * (self.p.r50_len - (p.rule50 as i32).min(100)) / self.p.r50_len;
        if self.p.mat_mul != 0 || self.p.mat_base != 1024 {
            let n = |b: Bb| b.count_ones() as i32;
            let m = n(p.types[KNIGHT] | p.types[BISHOP]) * 3 + n(p.types[ROOK]) * 5 + n(p.types[QUEEN]) * 9 + n(p.types[PAWN]);
            v = v * (self.p.mat_base + self.p.mat_mul * m / 78) / 1024;
        }
        let v = v + known + corr / 512;
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline(always)]
    fn check_stop(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        // The first look at every move is always finished: there must be an answer.
        if self.nodes >= self.lim.nodes && self.cur_depth > 1 {
            self.stopped = true;
            return true;
        }
        // Not at node 0: with no time at all the answer would be the first legal move, unseen.
        if self.nodes & 1023 == 0 && (self.nodes > 0 || self.id != 0) {
            if !self.sh.is_on(self.number) {
                self.stopped = true;
                return true;
            }
            self.sh.counters[self.id].0.store(self.nodes, Relaxed);
            if AHEAD {
                self.core.block();
            }
            if self.id == 0
                && self.hard_ms < f64::MAX
                && self.elapsed() >= self.hard_ms
                && !self.sh.pondering.load(Relaxed)
            {
                self.sh.stop.store(true, Relaxed);
                self.stopped = true;
            }
        }
        self.stopped
    }

    pub fn elapsed(&self) -> f64 {
        if self.lim.per_ms > 0 {
            return self.nodes as f64 / self.lim.per_ms as f64;
        }
        self.start.ms()
    }

    /// Draw by rule? A single repetition inside the search counts, because
    /// whoever could avoid it had the chance.
    #[inline(always)]
    fn draw_score(&self, p: &Position, ply: usize) -> Option<i32> {
        let n = self.keys.len();
        let lim = (p.rule50.min(p.since_null) as usize).min(n - 1);
        let mut seen = 0;
        let mut i = 4;
        while i <= lim {
            if self.keys[n - 1 - i] == p.key {
                seen += 1;
                if i < ply || seen == 2 {
                    return Some(self.draw(p));
                }
            }
            i += 2;
        }
        if p.rule50 >= 100 && (!p.in_check() || p.has_legal_move()) || p.insufficient() {
            return Some(self.draw(p));
        }
        None
    }

    /// Tiny noise keeps the search from treating all drawing lines alike. An
    /// aggressive BOJE counts a draw as a small loss for itself.
    /// (An idea of Ethereal and Stockfish.)
    #[inline(always)]
    fn draw(&self, p: &Position) -> i32 {
        let d = self.p.agg_draw;
        (if self.p.no_dice != 0 { 0 } else { 1 - (self.nodes & 2) as i32 }) + if p.stm as usize == self.root_stm { -d } else { d }
    }

    #[inline(always)]
    fn make(&mut self, p: &Position, mv: Move, s: usize) -> Position {
        self.sh.tt.prefetch(p.key_after(mv));
        self.ss[s].mv = mv;
        self.ss[s].pc = pc_to(p, mv);
        self.ss[s].quiet = !mv.is_noisy();
        self.ss[s].victim = p.captured(mv) as u8;
        self.nn.push(p, mv);
        self.nn.ask_at_the_move();
        let c = p.after(mv);
        self.hist.prefetch_correction(&c, self.ss[s].pc, self.ss[s - 1].pc);
        self.keys.push(c.key);
        self.nodes += 1;
        #[cfg(any(feature = "same", feature = "check"))]
        {
            self.trail = (self.trail ^ c.key).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        }
        c
    }

    #[inline(always)]
    fn unmake(&mut self) {
        self.nn.pop();
        self.keys.pop();
    }

    #[inline(always)]
    fn ctx(&self, p: &Position, s: usize) -> Ctx {
        Ctx { c1: self.ss[s - 1].pc, c2: self.ss[s - 2].pc, c4: self.ss[s - 4].pc, c6: self.ss[s - 6].pc, pawn: pawn_ix(p), ply: s - OFF }
    }

    #[inline(always)]
    fn quiet_hist(&self, p: &Position, c: &Ctx, ni: &NodeInfo, mv: Move) -> i32 {
        let ix = pc_to(p, mv);
        let h = &self.hist;
        h.main[p.stm as usize][has(ni.threats, mv.from()) as usize][has(ni.threats, mv.to()) as usize][mv.from_to()]
            as i32
            + h.cont[c.c1][ix] as i32
            + h.cont[c.c2][ix] as i32
            + if self.p.no_pawnhist != 0 { 0 } else { h.pawn[c.pawn][ix] as i32 }
            + if self.p.hist_c4 != 0 { h.cont[c.c4][ix] as i32 * self.p.hist_c4 / 64 } else { 0 }
    }

    #[inline(always)]
    fn bump_quiet(&mut self, p: &Position, c: &Ctx, ni: &NodeInfo, mv: Move, b: i32) {
        let ix = pc_to(p, mv);
        let h = &mut self.hist;
        grav(
            &mut h.main[p.stm as usize][has(ni.threats, mv.from()) as usize][has(ni.threats, mv.to()) as usize]
                [mv.from_to()],
            b,
        );
        grav(&mut h.cont[c.c1][ix], b);
        grav(&mut h.cont[c.c2][ix], b);
        grav(&mut h.cont[c.c4][ix], b * self.p.c4_learn / 64);
        if self.p.ord_c6 > 0 {
            grav(&mut h.cont[c.c6][ix], b / 2);
        }
        if self.p.no_pawnhist == 0 {
            grav(&mut h.pawn[c.pawn][ix], b);
        }
        if c.ply < LOW {
            grav(&mut h.low[c.ply][mv.from_to()], b);
        }
    }

    /// Judge the opponent's last quiet move, `prev`, by what it led to. `us` is to move.
    #[inline(always)]
    fn bump_prev(&mut self, us: usize, s: usize, prev: &Ss, b: i32) {
        let before = self.ss[s - 2].pc;
        grav(&mut self.hist.cont[before][prev.pc], b);
        let (f, t) = prev.danger;
        grav(&mut self.hist.main[us ^ 1][f as usize][t as usize][prev.mv.from_to()], b * self.p.prev_half / 64);
    }

    #[inline(always)]
    fn bump_noisy(&mut self, p: &Position, mv: Move, b: i32) {
        let v = p.captured(mv);
        grav(&mut self.hist.cap[pidx(p.board[mv.from()])][mv.to()][v], b);
    }

    fn search<const PV: bool>(
        &mut self,
        p: &Position,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        cut: bool,
    ) -> i32 {
        if depth <= 0 {
            return self.qsearch::<PV>(p, alpha, beta, ply);
        }
        if self.check_stop() {
            return 0;
        }
        stat!(0);
        let root = ply == 0;
        let s = ply + OFF;
        // What the node is worth at least, because it can repeat a position.
        let mut floor = -INF;
        if PV {
            self.pv_len[ply] = 0;
            self.seldepth = self.seldepth.max(ply + 1);
        }
        let in_check = p.in_check();
        if !root {
            if let Some(d) = self.draw_score(p, ply) {
                return d;
            }
            if ply >= MAX_PLY - 1 {
                return if in_check { 0 } else { self.evaluate(p) };
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
            // We can force at least a draw by repeating.
            if alpha < 0 && p.can_repeat(&self.keys, ply, self.p.rep_own != 0) {
                let d = self.draw(p);
                alpha = alpha.max(d);
                if alpha >= beta {
                    return alpha;
                }
                if self.p.rep_floor != 0 {
                    floor = d;
                }
            }
        }
        depth = depth.min(MAX_PLY as i32 - 2);
        let depth0 = depth;

        let us = p.stm as usize;
        let excluded = self.ss[s].excluded;
        let singular = excluded.is_some();
        self.ss[s + 1].killer = Move::NONE;
        self.ss[s + 1].excluded = Move::NONE;
        self.ss[s + 2].cutoffs = 0;
        self.ss[s].reduction = 0;

        if AHEAD && self.core.alone && self.ss[s - 1].new && !in_check && !singular {
            self.nn.prepare(p);
        }
        let hit = if singular { None } else { self.sh.tt.probe(p.key) };
        if !singular {
            self.ss[s].new = hit.is_none();
        }
        let (mut tt_move, mut tt_score, mut tt_depth, mut tt_bound, mut tt_pv, mut tt_eval) =
            (Move::NONE, 0, -1, tt::NONE, PV, NO_EVAL);
        if let Some(h) = hit {
            tt_move = h.mv;
            tt_score = from_tt(h.score, ply);
            tt_depth = h.depth;
            tt_bound = h.bound;
            tt_pv |= h.pv && self.p.no_ttpv == 0;
            tt_eval = h.eval;
        }
        if root {
            tt_move = self.root_hint;
        } else if tt_move.is_some() && !p.is_legal(tt_move) {
            tt_move = Move::NONE;
            tt_bound = tt::NONE;
            if self.p.tt_ill != 0 {
                tt_eval = NO_EVAL;
                tt_depth = -1;
                tt_pv = PV;
            }
        }

        if !PV
            && !singular
            && tt_bound != tt::NONE
            && tt_depth >= depth + (self.p.tt_high != 0 && tt_score >= beta) as i32
            && (self.p.tt_node == 0 || cut == (tt_score >= beta) || depth > 5)
            && tt_bound & (if tt_score >= beta { tt::LOWER } else { tt::UPPER }) != 0
            && p.rule50 < 90
        {
            if tt_score >= beta && tt_move.is_some() && !tt_move.is_noisy() && self.p.no_ttpraise == 0 {
                let ni = self.node_info(p);
                let c = self.ctx(p, s);
                let b = (self.p.hb_mul * depth).min(self.p.hb_max);
                self.bump_quiet(p, &c, &ni, tt_move, b);
            }
            if tt_score >= beta && self.p.early_mul > 0 {
                let prev = self.ss[s - 1];
                if prev.quiet && prev.mv.is_some() && prev.mc <= 2 {
                    self.bump_prev(us, s, &prev, -(self.p.early_mul * depth).min(self.p.hm_max));
                }
            }
            stat!(2);
            return tt_score;
        }
        // A bound far above beta from a slightly shallower search will do as well.
        if self.p.ttc > 0
            && !PV
            && !singular
            && tt_bound & tt::LOWER != 0
            && tt_depth >= (depth - self.p.ttc_gap).max(1)
            && tt_score >= beta + 1000 - self.p.ttc
            && tt_score < MATE_BOUND
            && beta.abs() < MATE_BOUND
            && p.rule50 < 90
        {
            return (tt_score + beta) / 2;
        }
        if !singular {
            self.ss[s].tt_pv = tt_pv;
        }

        // Will passing be tried? Then its hash entry is on its way while this position is evaluated: a pass is made in no time, so nothing else
        // would hide the wait. (Good enough before the opponent's last move is mostly good enough now.)
        if RELW > 0 && cut && !in_check && !singular && tt_eval == NO_EVAL && self.ss[s - 1].mv.is_some() && self.ss[s - 1].eval != NO_EVAL && -self.ss[s - 1].eval >= beta {
            self.sh.tt.prefetch(p.key_after_null());
        }

        // Static evaluation.
        let mut raw = NO_EVAL;
        let mut eval = NO_EVAL;
        let mut corr = 0;
        if in_check {
            self.ss[s].eval = NO_EVAL;
        } else if singular {
            eval = self.ss[s].eval;
        } else {
            raw = if tt_eval != NO_EVAL { tt_eval } else if RELW > 0 && self.two_looks(p) { self.cheap_look(p) } else { self.evaluate(p) };
            corr = self.hist.correction(p, self.ss[s - 1].pc, self.ss[s - 2].pc, &self.cw);
            if (self.p.cor_pass | self.p.cor_shield | self.p.cor_tens) != 0 {
                corr += self.hist.more_correction(p, [self.p.cor_pass, self.p.cor_shield, self.p.cor_tens]);
            }
            if RELW > 0 {
                raw = self.full_if_needed(p, tt_eval, raw, corr, (alpha, beta), if depth <= 3 { self.p.look_low } else { self.p.look_deep });
            }
            eval = self.adjust(tt::unmark(raw).0, corr, p);
            self.ss[s].eval = eval;
            if hit.is_none() {
                self.sh.tt.store(p.key, Move::NONE, 0, raw, 0, tt::NONE, tt_pv);
            } else if tt_bound != tt::NONE
                && tt_score.abs() < MATE_BOUND
                && tt_bound & (if tt_score > eval { tt::LOWER } else { tt::UPPER }) != 0
            {
                eval = tt_score;
            }
        }
        let stat = self.ss[s].eval;
        let prev = self.ss[s - 1];
        let improving = !in_check && {
            let a = self.ss[s - 2].eval;
            let b = self.ss[s - 4].eval;
            if a != NO_EVAL {
                stat > a
            } else if b != NO_EVAL {
                stat > b
            } else {
                true
            }
        };
        let improving = improving || self.p.imp_beta > 0 && !in_check && stat >= beta + 400 - self.p.imp_beta;
        let worse = !in_check && prev.eval != NO_EVAL && stat > -prev.eval;

        if !in_check && !singular && !root && prev.eval != NO_EVAL {
            // The change in evaluation tells how good the last quiet move was.
            if prev.quiet && prev.mv.is_some() && self.p.hind_hist > 0 {
                let b = (-self.p.hind_hist * (prev.eval + stat)).clamp(-1200, 1200);
                let (f, t) = prev.danger;
                grav(&mut self.hist.main[us ^ 1][f as usize][t as usize][prev.mv.from_to()], b);
                if self.p.hind_more != 0 && prev.pc < NO_PC {
                    grav(&mut self.hist.pawn[pawn_ix(p)][prev.pc], b * self.p.hind_more / 64);
                }
            }
            // Depth changed in hindsight: after Stockfish.
            if prev.reduction >= self.p.hind_up && !worse {
                depth += 1;
            } else if prev.reduction >= 1 && depth >= 2 && stat + prev.eval > self.p.hind_down {
                depth -= 1;
            }
        }

        if !PV && !in_check && !singular {
            // Razoring: hopeless unless a capture saves the day.
            if depth <= self.p.razor_depth && eval < alpha - self.p.razor_base - self.p.razor_mul * depth * depth && alpha.abs() < MATE_BOUND
            {
                let v = self.qsearch::<false>(p, alpha, alpha + 1, ply);
                stat!(3);
                if v <= alpha {
                    stat!(4);
                    return v;
                }
            }
            // Reverse futility: so good that even a margin less is enough.
            if (!tt_pv || self.p.rfp_pv > 0) && depth <= self.p.rfp_depth && beta > -MATE_BOUND && eval < MATE_BOUND {
                let m = self.p.rfp_base
                    + if tt_pv { 1000 - self.p.rfp_pv } else { 0 }
                    + self.p.rfp_mul * depth
                    + if cut { 0 } else { self.p.rfp_all }
                    - self.p.rfp_imp * improving as i32
                    - self.p.rfp_worse * worse as i32
                    + corr.abs() / 512 * self.p.rfp_corr / 64;
                if eval - m >= beta {
                    stat!(5);
                    return beta + (eval - beta) * self.p.rfp_ret / 64;
                }
            }
            // Null move: if passing still beats beta, a real move will too.
            // (The conditions and the check at high depth: after Stockfish.)
            if (cut || self.p.nmp_any != 0)
                && prev.mv.is_some()
                && eval >= beta
                && stat >= beta - self.p.nmp_slope * depth + self.p.nmp_margin
                && beta > -MATE_BOUND
                && ply >= self.nmp_min
                && p.has_pieces(us)
            {
                let r = self.p.nmp_base + depth / self.p.nmp_div + ((eval - beta) / self.p.nmp_eval).min(self.p.nmp_cap);
                let mut c = *p;
                c.make_null();
                self.ss[s].mv = Move::NONE;
                self.ss[s].pc = NO_PC;
                self.ss[s].quiet = false;
                (self.ss[s].mc, self.ss[s].record) = (0, 0);
                self.ss[s + 1].exts = self.ss[s].exts;
                self.sh.tt.prefetch(c.key);
                self.keys.push(c.key);
                self.nodes += 1;
                let v = -self.search::<false>(&c, -beta, -beta + 1, depth - r, ply + 1, false);
                self.keys.pop();
                stat!(6);
                if self.stopped {
                    return 0;
                }
                if v >= beta {
                    stat!(7);
                    let v = if v >= MATE_BOUND { beta } else { v };
                    if self.nmp_min != 0 || depth < self.p.nmp_verify {
                        return v;
                    }
                    // Verify at high depth without null moves for our side.
                    self.nmp_min = ply + (3 * (depth - r) / 4).max(1) as usize;
                    let w = self.search::<false>(p, beta - 1, beta, depth - r, ply, false);
                    self.nmp_min = 0;
                    if w >= beta {
                        return v;
                    }
                }
            }
        }

        // Without a hash move the ordering is poor; do not spend full depth.
        let shallow = self.p.iir_gap > 0 && !singular && !root && tt_depth + 17 - self.p.iir_gap < depth;
        if (PV || cut) && depth >= self.p.iir_depth && (tt_move.is_none() || shallow) {
            depth -= 1 + (self.p.iir_two > 0 && cut && depth >= 17 - self.p.iir_two) as i32;
        }

        let ni = self.node_info(p);
        let ctx = self.ctx(p, s);

        // ProbCut: a good capture that beats beta by a margin at low depth.
        if !PV && !in_check && !singular && depth >= self.p.pc_depth && beta.abs() < MATE_BOUND {
            let pb = beta + self.p.pc_margin - self.p.pc_imp * improving as i32;
            if !(tt_bound != tt::NONE && tt_depth >= depth - 3 && tt_score < pb) {
                let need = (pb - stat) * self.p.pc_see / 100;
                let first = if tt_move.is_noisy() && p.see_ge_at(tt_move, need, &ni) { tt_move } else { Move::NONE };
                let mut pk = Picker::new(Mode::ProbCut, first, Move::NONE, need);
                loop {
                    let mv = pk.next(p, &self.hist, &ctx, &ni, &self.p);
                    if mv.is_none() {
                        break;
                    }
                    let c = self.make(p, mv, s);
                    self.ss[s + 1].exts = self.ss[s].exts;
                    (self.ss[s].mc, self.ss[s].record) = (1, 0);
                    let mut v = -self.qsearch::<false>(&c, -pb, -pb + 1, ply + 1);
                    let pd = depth - self.p.pc_red;
                    if v >= pb && pd > 0 {
                        v = -self.search::<false>(&c, -pb, -pb + 1, pd, ply + 1, !cut);
                    }
                    self.unmake();
                    if self.stopped {
                        return 0;
                    }
                    if v >= pb {
                        stat!(8);
                        self.sh.tt.store(p.key, mv, to_tt(v, ply), raw, (pd + 1).max(1), tt::LOWER, tt_pv);
                        return if v.abs() < MATE_BOUND { v - (pb - beta) } else { v };
                    }
                }
            }
        }

        let mut best = -INF;
        let mut best_move = Move::NONE;
        let mut mc = 0;
        let mut quiets = [Move::NONE; 64];
        let mut noisies = [Move::NONE; 32];
        let (mut nq, mut nn) = (0, 0);
        let tt_noisy = tt_move.is_noisy();
        let killer = if self.p.no_killer != 0 { Move::NONE } else { self.ss[s].killer };
        let mut pk = Picker::new(Mode::Main, tt_move, killer, 0);
        // Late move pruning: how long to wait, in 1/64 of the usual.
        let mut wait = 64;
        if worse {
            wait += self.p.lmp_worse;
        }
        if !in_check {
            wait += self.p.lmp_eval * (stat - alpha).clamp(-400, 400) / 400;
        }
        if PV {
            wait += self.p.lmp_pv;
        }

        loop {
            let mv = pk.next(p, &self.hist, &ctx, &ni, &self.p);
            if mv.is_none() {
                break;
            }
            if mv == excluded {
                continue;
            }
            if root && (!self.root_moves.contains(&mv) || self.root_skip.contains(&mv)) {
                continue;
            }
            mc += 1;
            let quiet = !mv.is_noisy();
            let check = p.gives_check(mv, &ni);
            let h = if quiet {
                self.quiet_hist(p, &ctx, &ni, mv)
            } else {
                self.hist.cap[pidx(p.board[mv.from()])][mv.to()][p.captured(mv)] as i32
            };
            let mut r = self.lmr[quiet as usize][depth.min(63) as usize][mc.min(63) as usize];
            let hr = h * 1024 / if quiet { self.p.lmr_hist } else { self.p.lmr_nhist };

            let threat =
                (self.p.thr_lmr | self.p.thr_fut) != 0 && quiet && mc > 1 && !in_check && pk.threat(p, &ni, mv);

            // Shallow pruning.
            if !root && best > -MATE_BOUND && p.has_pieces(us) {
                let ld = (depth - 1 - (r - hr) / 1024).max(0);
                if quiet {
                    let lim =
                        (self.p.lmp_base + self.p.lmp_mul * depth * depth) * wait / 64 / if self.p.lmp_same != 0 { 85 } else if improving { 64 } else { 128 };
                    if mc > lim {
                        stat!(21);
                        pk.skip_quiets = true;
                        continue;
                    }
                    let fv = stat + self.p.fp_base + self.p.fp_mul * ld + h * self.p.fp_hist / HMAX
                        + if threat { self.p.thr_fut } else { 0 }
                        + corr.abs() / 512 * self.p.fp_corr / 64;
                    if !in_check && !check && ld <= self.p.fp_depth && fv <= alpha {
                        stat!(22);
                        if self.p.fut_floor != 0 && best < fv {
                            best = fv;
                        }
                        pk.skip_quiets = true;
                        continue;
                    }
                    if ld <= self.p.hp_depth && h < -self.p.hp_mul * depth {
                        stat!(23);
                        continue;
                    }
                    if !p.see_ge_at(mv, -self.p.see_quiet * ld * ld, &ni) {
                        stat!(24);
                        continue;
                    }
                } else {
                    let fv = stat + self.p.cfp_base + self.p.cfp_mul * ld + SEE_VAL[p.captured(mv)] * 2 + h / 64;
                    if !in_check && !check && ld <= self.p.cfp_depth && !mv.is_promo() && fv <= alpha {
                        if self.p.fut_floor != 0 && best < fv {
                            best = fv;
                        }
                        continue;
                    }
                    if !p.see_ge_at(mv, -self.p.see_noisy * depth - h * self.p.see_nhist / 4096, &ni) {
                        continue;
                    }
                }
            }

            // Singular extension: is the hash move much better than the rest?
            // (Conditions, multi-cut and negative extensions: after Stockfish.)
            let mut ext = 0;
            if mv == tt_move
                && !root
                && !singular
                && depth >= self.p.se_depth + tt_pv as i32
                && tt_depth >= depth - self.p.se_ttd
                && tt_bound & tt::LOWER != 0
                && tt_score.abs() < MATE_BOUND
                && ply < 2 * self.cur_depth as usize
            {
                let sb = tt_score - depth * (self.p.se_mul + if tt_pv && !PV { self.p.se_ttpv } else { 0 }) / 64;
                self.ss[s].excluded = mv;
                let v = self.search::<false>(p, sb - 1, sb, (depth - 1) * self.p.se_half / 64, ply, cut);
                self.ss[s].excluded = Move::NONE;
                if self.stopped {
                    return 0;
                }
                stat!(16);
                if v < sb {
                    stat!(17);
                    ext = 1;
                    if depth < self.p.se_node {
                        depth += 1;
                    }
                    let more = if PV { 200 - self.p.se_pv } else { 0 };
                    let double = self.p.se_double + more + if quiet { 0 } else { self.p.se_dnoisy } - corr.abs() / 512 * self.p.se_corr / 64;
                    if (!PV || self.p.se_pv > 0) && v < sb - double && self.ss[s].exts < self.p.se_limit {
                        stat!(18);
                        ext = 2;
                        let triple = self.p.se_triple + more + if quiet { 0 } else { 200 - self.p.se_tnoisy };
                        if (quiet || self.p.se_tnoisy > 0) && v < sb - triple {
                            ext = 3;
                        }
                    }
                } else if v >= beta && v.abs() < MATE_BOUND && self.p.no_multicut == 0 {
                    // Several moves beat beta: cut without searching deeper.
                    stat!(19);
                    return v;
                } else if tt_score >= beta {
                    ext = -self.p.se_neg_tt;
                } else if cut {
                    ext = -self.p.se_neg_cut;
                }
            }

            if PV && !root && ext == 0 && (self.p.chk_ext | self.p.recap_ext) != 0 && mc == 1 {
                let again = self.p.recap_ext != 0 && !quiet && prev.mv.is_some() && !prev.quiet && mv.to() == prev.mv.to();
                if (self.p.chk_ext != 0 && check || again) && ply < 2 * self.cur_depth as usize && p.see_ge_at(mv, 0, &ni) {
                    ext = 1;
                }
            }

            if AHEAD && self.core.alone && quiet {
                // The next quiet move will probably be searched as well: ask for its hash entry now.
                if let Some(m) = pk.next_quiet() {
                    self.sh.tt.prefetch(p.key_after(m));
                }
            }
            let nodes0 = self.nodes;
            let c = self.make(p, mv, s);
            self.ss[s].danger = (has(ni.threats, mv.from()), has(ni.threats, mv.to()));
            self.ss[s + 1].exts = self.ss[s].exts + (ext >= 2) as i32;
            (self.ss[s].mc, self.ss[s].record) = (mc, if quiet { h } else { 0 });
            let mut nd = depth - 1 + ext;
            let mut v = 0;

            if depth >= 2 && mc > 1 + if root { self.p.root_full } else { 0 } {
                if tt_pv {
                    r -= self.p.lmr_pv;
                }
                if cut {
                    r += self.p.lmr_cut;
                }
                if !improving {
                    r += self.p.lmr_imp;
                }
                if tt_noisy {
                    r += self.p.lmr_ttcap;
                }
                if check {
                    r -= self.p.lmr_check;
                }
                if self.ss[s + 1].cutoffs > self.p.cutoff_n {
                    r += self.p.lmr_cutoffs;
                }
                if mv == killer {
                    r -= self.p.lmr_killer;
                }
                r -= corr.abs() / 512 * self.p.lmr_corr;
                r += self.p.lmr_sa + self.p.lmr_sb + self.p.lmr_sc;
                r -= hr;
                if tt_depth >= depth {
                    r -= self.p.lmr_ttdepth;
                }
                if !PV && !cut {
                    r += self.p.lmr_all;
                }
                if worse {
                    r += self.p.lmr_worse;
                }
                if PV && self.p.lmr_delta > 0 {
                    r -= self.p.lmr_delta * (beta - alpha) / self.root_delta;
                }
                if cut && tt_move.is_none() {
                    r += self.p.lmr_cutnt;
                }
                if tt_pv && tt_bound != tt::NONE && tt_score > alpha {
                    r -= self.p.lmr_ttpv;
                }
                if !in_check {
                    r -= self.p.lmr_eval * (stat - alpha).clamp(-400, 400) / 400;
                    if self.p.lmr_rise != 0 && self.ss[s - 2].eval != NO_EVAL {
                        r -= self.p.lmr_rise * (stat - self.ss[s - 2].eval).clamp(-200, 200) / 200;
                    }
                }
                if self.p.lmr_bad != 0 && !quiet && pk.in_bad_captures() {
                    r += self.p.lmr_bad;
                }

                r += self.p.lmr_phist * prev.record / HMAX;
                if quiet {
                    let ours = self.ss[s - 2].mv;
                    if self.p.undo != 0 && ours.is_some() && mv.from() == ours.to() && mv.to() == ours.from() {
                        r += self.p.undo;
                    }
                    let pt = (p.board[mv.from()] & 7) as usize;
                    if self.p.esc_lmr != 0 && has([0, ni.by_pawn, ni.by_pawn, ni.by_minor, ni.by_rook, 0][pt], mv.from()) {
                        r -= self.p.esc_lmr;
                    }
                    if self.p.push_lmr != 0 && pt == PAWN && (if us == 0 { mv.to() >> 3 } else { 7 - (mv.to() >> 3) }) >= 5 {
                        r -= self.p.push_lmr;
                    }
                } else if self.p.lmr_vic != 0 {
                    r -= self.p.lmr_vic * SEE_VAL[p.captured(mv)] / 100;
                }
                if !PV && !cut {
                    if self.p.cutoff_all != 0 && self.ss[s + 1].cutoffs > self.p.cutoff_n {
                        r += self.p.cutoff_all;
                    }
                    if self.p.all_scale != 0 {
                        r += r * self.p.all_scale / (256 * depth + 254);
                    }
                }
                if threat {
                    r -= self.p.thr_lmr;
                }
                let plies = if self.p.lmr_frac > 0 {
                    // The same position is always rounded the same way, or iterations and
                    // transpositions could not use each other's results.
                    (r + ((c.key >> 48) as i32 % 1024 - 512) * self.p.lmr_frac / 1024) >> 10
                } else {
                    r / 1024
                };

                // Never reduce into quiescence; PV nodes may even gain a ply.
                let rd = if nd <= 1 { nd } else { (nd - plies).clamp(1, nd + (PV || self.p.lmr_ext != 0) as i32) };
                self.ss[s].reduction = nd - rd;
                v = -self.search::<false>(&c, -alpha - 1, -alpha, rd, ply + 1, true);
                self.ss[s].reduction = 0;
                stat!(13);
                stat!(30, (nd - rd).max(0));
                // The second look, a little deeper or shallower: after Stockfish.
                if v > alpha && rd < nd {
                    stat!(14);
                    if !root {
                        nd += (v > best + self.p.lmr_deeper + 2 * nd) as i32 - (v < best + self.p.lmr_shallow) as i32;
                    }
                    if rd < nd {
                        v = -self.search::<false>(&c, -alpha - 1, -alpha, nd, ply + 1, !cut);
                    }
                    stat!(15, v > alpha);
                    if quiet {
                        let ix = self.ss[s].pc;
                        let b = if v >= beta {
                            if self.p.no_postbonus != 0 { 0 } else { (self.p.hb_mul * nd).min(self.p.hb_max) }
                        } else if v <= alpha {
                            -(self.p.post_bad * nd).min(self.p.hm_max)
                        } else {
                            0
                        };
                        grav(&mut self.hist.cont[ctx.c1][ix], b);
                    }
                }
            } else if !PV || mc > 1 {
                v = -self.search::<false>(&c, -alpha - 1, -alpha, nd, ply + 1, !cut);
            }
            if PV && (mc == 1 || v > alpha) {
                v = -self.search::<true>(&c, -beta, -alpha, nd, ply + 1, false);
            }
            self.unmake();
            if self.stopped {
                return 0;
            }
            if root {
                self.root_nodes[mv.from_to()] += self.nodes - nodes0;
            }

            if v > best {
                best = v;
                if v > alpha {
                    best_move = mv;
                    if PV {
                        self.save_pv(ply, mv);
                    }
                    if root {
                        self.root_best = mv;
                        self.root_score = v;
                    }
                    if v >= beta {
                        stat!(9);
                        stat!(10, mc == 1);
                        stat!(11, mc);
                        stat!(12, quiet);
                        stat!(28, mc == 1 && tt_move.is_none());
                        stat!(29, tt_move.is_none());
                        // Which cutoffs count: after Stockfish.
                        self.ss[s].cutoffs += (ext < 2 || PV) as i32;
                        break;
                    }
                    alpha = v;
                    // Later moves are unlikely to improve again.
                    // (After Stockfish.)
                    if depth > 2 && depth < self.p.alpha_to && v.abs() < MATE_BOUND {
                        depth = (depth - self.p.alpha_red).max(1);
                    }
                }
            }
            if mv != best_move {
                if quiet {
                    if nq < 64 {
                        quiets[nq] = mv;
                        nq += 1;
                    }
                } else if nn < 32 {
                    noisies[nn] = mv;
                    nn += 1;
                }
            }
        }

        if mc == 0 {
            return if singular {
                alpha
            } else if in_check {
                -MATE + ply as i32
            } else {
                self.draw(p)
            };
        }

        stat!(31, best < beta);
        // Learn from the result.
        if best_move.is_some() {
            let far = (self.p.bonus_far > 0 && best >= beta + 1000 - self.p.bonus_far) as i32;
            let b = (self.p.hb_mul * (depth + far) - self.p.bonus_off).min(self.p.hb_max);
            let m = (self.p.hm_mul * depth - self.p.bonus_off).min(self.p.hm_max);
            if !best_move.is_noisy() {
                self.ss[s].killer = best_move;
                // A quick cutoff at depth 1 proves little.
                if depth > 1 || nq > 0 || self.p.quick_cut != 0 {
                    self.bump_quiet(p, &ctx, &ni, best_move, b);
                }
                for (i, &q) in quiets[..nq].iter().enumerate() {
                    self.bump_quiet(p, &ctx, &ni, q, -m + m * (self.p.malus_less * i as i32).min(384) / 512);
                }
            } else {
                self.bump_noisy(p, best_move, b);
            }
            for &q in &noisies[..nn] {
                self.bump_noisy(p, q, -m);
            }
            if self.p.early_mul > 0
                && best >= beta
                && !singular
                && !root
                && prev.quiet
                && prev.mv.is_some()
                && prev.mc <= 2
            {
                // One of the opponent's first choices, and it is refuted.
                self.bump_prev(us, s, &prev, -(self.p.early_mul * depth).min(self.p.hm_max));
            }
        } else if prev.mv.is_some() && !root && prev.pc < NO_PC {
            // Every reply failed, so the opponent's last move was good.
            if prev.quiet && !(singular && self.p.prior_sing != 0) {
                let mut share = 100;
                if prev.mc > 6 {
                    share += self.p.prior_late;
                }
                if depth > 5 {
                    share += self.p.prior_deep;
                }
                if !in_check && best <= stat - 100 {
                    share += self.p.prior_gap;
                }
                self.bump_prev(us, s, &prev, (self.p.prior_mul * depth * share / 100).min(self.p.hb_max));
            } else if self.p.prior_cap > 0 && !singular {
                let b = (self.p.prior_cap * depth).min(self.p.hb_max);
                grav(&mut self.hist.cap[prev.pc / 64][prev.pc % 64][prev.victim as usize], b);
            }
        }

        if best < floor && !singular {
            best = floor;
        }
        // A score above beta is drawn towards it: after Stockfish.
        if best >= beta && best.abs() < MATE_BOUND && beta.abs() < MATE_BOUND {
            best = (best * depth * 64 + beta * self.p.hi_beta) / (depth * 64 + self.p.hi_beta);
        }

        if !singular {
            let bound = if best >= beta {
                tt::LOWER
            } else if PV && best_move.is_some() {
                tt::EXACT
            } else {
                tt::UPPER
            };
            if self.p.ttpv_up > 0 && bound == tt::UPPER && !root && depth >= 17 - self.p.ttpv_up && self.ss[s - 1].tt_pv {
                tt_pv = true;
            }
            if let Some(h) = &mut self.harvest {
                if depth0 >= h.min_depth && !root && !in_check && !best_move.is_noisy() && best.abs() < 8000 {
                    // (Without the mark of a cheap look, which means nothing outside the hash table.)
                    h.offer(p, best, tt::unmark(raw).0, bound, depth0);
                }
            }
            if !(root && !self.root_skip.is_empty()) {
                self.sh.tt.store(p.key, best_move, to_tt(best, ply), raw, depth, bound, tt_pv);
            }
            if !in_check
                // (In a program with the feature "same" the cheap look is the only one that says anything.)
                && (!tt::unmark(raw).1 || cfg!(feature = "same"))
                && !best_move.is_noisy()
                && !(bound == tt::LOWER && best <= stat)
                && !(bound == tt::UPPER && best >= stat)
            {
                let (m1, m2) = (self.ss[s - 1].pc, self.ss[s - 2].pc);
                self.hist.update_correction(p, m1, m2, (best - stat) * depth / self.p.cor_rate);
                if (self.p.cor_pass | self.p.cor_shield | self.p.cor_tens) != 0 {
                    self.hist.update_more(p, [self.p.cor_pass, self.p.cor_shield, self.p.cor_tens], (best - stat) * depth / self.p.cor_rate);
                }
            }
        }
        best
    }

    fn save_pv(&mut self, ply: usize, mv: Move) {
        let n = if ply + 1 < MAX_PLY + 2 { self.pv_len[ply + 1] } else { 0 };
        let (a, b) = self.pv.split_at_mut(ply + 1);
        let n = n.min(MAX_PLY);
        a[ply][0] = mv;
        a[ply][1..=n].copy_from_slice(&b[0][..n]);
        self.pv_len[ply] = n + 1;
    }

    fn qsearch<const PV: bool>(&mut self, p: &Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.check_stop() {
            return 0;
        }
        if PV {
            self.pv_len[ply] = 0;
            self.seldepth = self.seldepth.max(ply + 1);
        }
        stat!(1);
        if let Some(d) = self.draw_score(p, ply) {
            return d;
        }
        let mut floor = -INF;
        if alpha < 0 && p.can_repeat(&self.keys, ply, self.p.rep_own != 0) {
            let d = self.draw(p);
            alpha = alpha.max(d);
            if alpha >= beta {
                return alpha;
            }
            if self.p.rep_floor != 0 {
                floor = d;
            }
        }
        let in_check = p.in_check();
        if ply >= MAX_PLY - 1 {
            return if in_check { 0 } else { self.evaluate(p) };
        }
        let s = ply + OFF;
        if AHEAD && self.core.alone && self.ss[s - 1].new && !in_check {
            self.nn.prepare(p);
        }
        let hit = self.sh.tt.probe(p.key);
        self.ss[s].new = hit.is_none();
        let (mut tt_move, mut tt_score, mut tt_bound, mut tt_pv, mut tt_eval) =
            (Move::NONE, 0, tt::NONE, PV, NO_EVAL);
        if let Some(h) = hit {
            tt_move = h.mv;
            tt_score = from_tt(h.score, ply);
            tt_bound = h.bound;
            tt_pv |= h.pv && self.p.no_ttpv == 0;
            tt_eval = h.eval;
            if !PV
                && tt_bound != tt::NONE
                && tt_bound & (if tt_score >= beta { tt::LOWER } else { tt::UPPER }) != 0
            {
                return tt_score;
            }
        }

        let mut raw = NO_EVAL;
        let mut best;
        let fut;
        if in_check {
            best = -MATE + ply as i32;
            fut = -INF;
            self.ss[s].eval = NO_EVAL;
        } else {
            raw = if tt_eval != NO_EVAL { tt_eval } else if RELW > 0 && self.two_looks(p) { self.cheap_look(p) } else { self.evaluate(p) };
            let mut corr = self.hist.correction(p, self.ss[s - 1].pc, self.ss[s - 2].pc, &self.cw);
            if (self.p.cor_pass | self.p.cor_shield | self.p.cor_tens) != 0 {
                corr += self.hist.more_correction(p, [self.p.cor_pass, self.p.cor_shield, self.p.cor_tens]);
            }
            if RELW > 0 {
                raw = self.full_if_needed(p, tt_eval, raw, corr, (alpha, beta), self.p.look_qs);
            }
            let stat = self.adjust(tt::unmark(raw).0, corr, p) + self.p.leaf_up;
            self.ss[s].eval = stat;
            best = stat;
            if tt_bound != tt::NONE
                && tt_score.abs() < MATE_BOUND
                && tt_bound & (if tt_score > best { tt::LOWER } else { tt::UPPER }) != 0
            {
                best = tt_score;
            }
            if best >= beta {
                stat!(26);
                if hit.is_none() {
                    self.sh.tt.store(p.key, Move::NONE, to_tt(best, ply), raw, 0, tt::LOWER, false);
                }
                return if best.abs() < MATE_BOUND { (best * 64 + beta * self.p.qs_beta) / (64 + self.p.qs_beta) } else { best };
            }
            alpha = alpha.max(best);
            fut = stat + self.p.qs_fut;
        }

        if tt_move.is_some() && (!p.is_legal(tt_move) || !(in_check || tt_move.is_noisy())) {
            tt_move = Move::NONE;
        }
        let ni = self.node_info(p);
        let ctx = self.ctx(p, s);
        let mut pk = Picker::new(if in_check { Mode::Main } else { Mode::Noisy }, tt_move, Move::NONE, 0);
        let mut best_move = Move::NONE;
        let mut mc = 0;
        let last_to = self.ss[s - 1].mv.to();
        loop {
            let mv = pk.next(p, &self.hist, &ctx, &ni, &self.p);
            if mv.is_none() {
                break;
            }
            mc += 1;
            if best > -MATE_BOUND {
                if !in_check {
                    let lone = self.p.qs_lone != 0 && p.colors[p.stm as usize].count_ones() == 1;
                    if mv.to() != last_to && !mv.is_promo() && !p.gives_check(mv, &ni) && !lone {
                        if mc > self.p.qs_moves {
                            continue;
                        }
                        let f = fut + SEE_VAL[p.captured(mv)] * 2;
                        if f <= alpha {
                            best = best.max(f);
                            continue;
                        }
                        if fut <= alpha && !p.see_ge_at(mv, 1, &ni) {
                            best = best.max(fut);
                            continue;
                        }
                    }
                } else if !mv.is_noisy() {
                    // One non-losing evasion is enough.
                    pk.skip_quiets = true;
                    continue;
                }
                if !p.see_ge_at(mv, -self.p.qs_see, &ni) {
                    continue;
                }
            }
            let c = self.make(p, mv, s);
            let v = -self.qsearch::<PV>(&c, -beta, -alpha, ply + 1);
            self.unmake();
            if self.stopped {
                return 0;
            }
            if v > best {
                best = v;
                if v > alpha {
                    best_move = mv;
                    if PV {
                        self.save_pv(ply, mv);
                    }
                    if v >= beta {
                        break;
                    }
                    alpha = v;
                }
            }
        }
        if in_check && mc == 0 {
            return -MATE + ply as i32;
        }
        if best < floor {
            best = floor;
        }
        if best >= beta && best.abs() < MATE_BOUND {
            best = (best * 64 + beta * self.p.qs_beta) / (64 + self.p.qs_beta);
        }
        let bound = if best >= beta { tt::LOWER } else { tt::UPPER };
        self.sh.tt.store(p.key, best_move, to_tt(best, ply), raw, 0, bound, tt_pv);
        best
    }

    fn set_time(&mut self, p: &Position) {
        self.soft_ms = f64::MAX;
        self.hard_ms = f64::MAX;
        let us = p.stm as usize;
        if let Some(t) = self.lim.movetime {
            // No clock can run out here, so 2% are care enough: the whole overhead cost a fifth of every move of 0.1 seconds.
            self.hard_ms = t.saturating_sub(self.overhead.min(1 + t / 50)).max(1) as f64;
        }
        if let Some(t) = self.lim.time[us] {
            let (t, lag, inc) = (t as f64, self.overhead as f64, self.lim.inc[us] as f64);
            let part = |percent: i32| percent as f64 / 100.0;
            // The lag of this move, and of the later ones what their increments do not pay for. When only the
            // reserve is left, quick moves out of the last eighth of the clock.
            let later = self.lim.movestogo.map_or(u64::MAX, |m| m.max(1) - 1).min(self.p.tm_lag as u64) as f64;
            let t = (t - lag - later * (lag - inc).max(0.0)).max((t - lag) / 8.0).max(1.0);
            let (opt, max) = if let Some(m) = self.lim.movestogo {
                let m = m.max(1) as f64;
                ((t / (m + 1.0) + inc * 0.8) * part(self.p.tm_mtg), t * if m <= 1.0 { 0.9 } else { 0.6 })
            } else {
                // Fewer moves are left as the game goes on, down to a constant.
                let g = (p.ply as f64 / 2.0).min(40.0);
                let left = (self.p.tm_div as f64 / 10.0 - g * part(self.p.tm_slope)).max(self.p.tm_least as f64);
                // No increment, or a tiny one (the clock holds 150 to 300 of them): the clock alone must
                // last to the end.
                let alone = ((t / inc.max(0.1) - 150.0) / 150.0).clamp(0.0, 1.0);
                let left = left.max(self.p.tm_dead as f64 * alone);
                (t / left + inc * part(self.p.tm_incr), t * 0.55)
            };
            let opt = match self.lim.time[us ^ 1] {
                Some(theirs) if self.p.tm_lead != 0 => {
                    // Twice the other clock (or half of it) is the full effect.
                    let (mine, theirs) = (self.lim.time[us].unwrap_or(1).max(1) as f64, theirs.max(1) as f64);
                    opt * (1.0 + part(self.p.tm_lead) * (mine / theirs).log2().clamp(-1.0, 1.0))
                }
                _ => opt,
            };
            self.soft_ms = (opt * self.p.tm_base as f64 / 100.0).min(max);
            self.hard_ms = self.hard_ms.min((self.soft_ms * part(self.p.tm_hard)).min(max)).max(1.0);
        }
    }

    /// See `go`.
    fn think(&mut self, p: &Position, keys: &[u64], lim: &Limits, start: Clock) {
        self.lim = lim.clone();
        self.start = start;
        self.root_stm = p.stm as usize;
        if self.root_stm != self.last_root_stm {
            // Stored scores favour the other side now.
            if self.styled || self.p.agg_draw != 0 {
                if self.id == 0 {
                    self.sh.tt.clear();
                }
                self.hist.forget_corrections();
            }
            self.last_root_stm = self.root_stm;
        }
        self.keys.clear();
        self.keys.extend_from_slice(keys);
        debug_assert_eq!(*self.keys.last().unwrap(), p.key);
        self.nodes = 0;
        self.stopped = false;
        self.nmp_min = 0;
        self.lines.clear();
        self.ss.fill(SS0);
        self.root_nodes.fill(0);
        self.hist.low.iter_mut().for_each(|t| t.fill(0));
        if std::mem::take(&mut self.fresh) {
            self.hist.begin(self.p.init_cont, self.p.init_pawn, self.p.init_cap);
        }
        self.hist.fade(self.p.fade_main, self.p.fade_cont, self.p.fade_cap, self.p.fade_pawn);
        self.nn.reset(p);
        self.set_time(p);
        let f_surp = if self.p.tm_surp == 0 || self.expect == 0 {
            1.0
        } else if self.expect == p.key {
            1.0 - self.p.tm_surp as f64 * 0.8 / 100.0
        } else {
            1.0 + self.p.tm_surp as f64 / 100.0
        };
        self.expect = 0;

        self.root_moves = p.legal_moves().as_slice().to_vec();
        if !lim.searchmoves.is_empty() {
            self.root_moves.retain(|m| lim.searchmoves.contains(m));
        }
        if self.root_moves.is_empty() {
            return;
        }
        let want = self.multipv.min(self.root_moves.len());
        self.lines = vec![Line::default(); want];
        self.lines[0].mv = self.root_moves[0];

        let mut stable = 0;
        let mut last_best = Move::NONE;
        // Running mean of the scores, for the centre of the next window.
        let mut mean: Option<i32> = None;
        let mut last_score = 0;
        // Average change of the score from one iteration to the next, in 1/16.
        let (mut swing, mut before) = (16 * self.p.asp_delta, None);
        // Every round goes deeper than the last by `leap` plies once `leap_from` is reached. One ply each time is the public way (Slate and Atkin, 1977),
        // from days when one more ply cost five times as much and doing all again a fifth. Today it costs 1.43 times as much, and 63% of all positions lay in
        // rounds before the last (measured here; steps of two are known from Plaat's MTD(f), 1996).
        let mut depth = 0;
        loop {
            let step = if depth >= self.p.leap_from { self.p.leap } else { 1 };
            if depth >= lim.depth {
                break;
            }
            // A depth that was asked for is searched, even if it lies inside a step.
            depth = (depth + step).min(lim.depth);
            self.cur_depth = depth;
            self.seldepth = 0;
            self.root_skip.clear();
            // Lines that this iteration has judged.
            let mut done = 0;
            for k in 0..want {
                self.root_hint = self.lines[k].mv;
                if self.root_skip.contains(&self.root_hint) {
                    self.root_hint = Move::NONE;
                }
                self.root_best = Move::NONE;
                let mut guess = self.lines[k].score;
                if self.p.asp_avg != 0 && k == 0 && guess.abs() < MATE_BOUND {
                    if let Some(m) = mean {
                        guess += (m - guess) * self.p.asp_avg / 64;
                    }
                }
                let mut delta = self.p.asp_delta + guess.abs() / self.p.asp_by;
                if self.p.asp_swing > 0 {
                    delta = (delta + self.p.asp_swing * (swing / 16 - self.p.asp_delta) / 64).max(4);
                }
                let (mut a, mut b) = (-INF, INF);
                if depth >= 4 {
                    a = (guess - delta).max(-INF);
                    b = (guess + delta).min(INF);
                }
                let mut fails = 0;
                loop {
                    self.root_delta = (b - a).max(1);
                    let v = self.search::<true>(p, a, b, (depth - fails).max(1), 0, false);
                    if self.stopped {
                        break;
                    }
                    if v <= a {
                        b = if self.p.asp_mid == 32 { (a + b) / 2 } else { a + (b - a) / 64 * self.p.asp_mid + (b - a) % 64 * self.p.asp_mid / 64 };
                        a = (v - delta).max(-INF);
                        fails = 0;
                    } else if v >= b {
                        // The new move goes first now, or it could be lost if time runs out.
                        self.root_hint = self.root_best;
                        b = (v + delta).min(INF);
                        fails = if self.p.asp_keep != 0 { 0 } else { (fails + 1).min(3) };
                    } else {
                        self.root_score = v;
                        break;
                    }
                    delta += delta * self.p.asp_grow / 64;
                    if delta > 1500 {
                        a = -INF;
                        b = INF;
                    }
                }
                // Even a cut-short iteration counts once a move has beaten alpha.
                if self.root_best.is_some() && (!self.stopped || self.root_score > -INF) {
                    let n = self.pv_len[0].max(1);
                    // Another line may have had this move: it gets the old one of this line.
                    if let Some(j) = (k + 1..want).find(|&j| self.lines[j].mv == self.root_best) {
                        self.lines.swap(k, j);
                    }
                    done = k + 1;
                    let l = &mut self.lines[k];
                    l.mv = self.root_best;
                    l.score = self.root_score;
                    l.depth = depth;
                    if self.pv[0][0] == self.root_best {
                        l.pv = self.pv[0][..n].to_vec();
                    } else {
                        l.pv = vec![self.root_best];
                    }
                }
                self.root_skip.push(self.lines[k].mv);
                if self.stopped {
                    break;
                }
            }
            self.root_skip.clear();
            // Lines that were not reached in time keep an old score, but no move is better than
            // the ones just judged.
            if let Some(top) = self.lines[..if self.stopped { done } else { 0 }].iter().map(|l| l.score).min() {
                self.lines[done..].iter_mut().for_each(|l| l.score = l.score.min(top));
            }
            // They may have no move yet; those go last.
            self.lines.sort_by_key(|x| (x.mv.is_none(), -x.score));
            if self.id == 0 && !self.quiet_output {
                self.report();
            }
            #[cfg(target_arch = "wasm32")]
            if depth >= 5 {
                crate::web::progress(&self.lines[0], p, self.nodes);
            }
            if self.stopped {
                break;
            }
            if self.nodes >= lim.soft_nodes {
                break;
            }
            let now = self.lines[0].score;
            if let Some(x) = before {
                let x: i32 = x;
                swing += ((now - x).abs().min(200) * 16 - swing) / 4;
            }
            before = Some(now);
            mean = if now.abs() < MATE_BOUND { Some(mean.map_or(now, |m| (m + now) / 2)) } else { None };
            if self.id != 0 {
                continue;
            }

            let l = &self.lines[0];
            if l.mv == last_best {
                // Counted in plies, not in rounds.
                stable += step;
            } else {
                stable = 0;
            }
            let drop = (last_score - l.score).clamp(-60, 160);
            last_best = l.mv;
            last_score = l.score;
            if self.soft_ms < f64::MAX && depth >= 5 && !self.sh.pondering.load(Relaxed) {
                let share = self.root_nodes[l.mv.from_to()] as f64 / self.nodes.max(1) as f64;
                let f_stab = 1.30 - self.p.tm_stab as f64 / 100.0 * stable.min(8) as f64;
                let f_drop = 1.0 + self.p.tm_drop as f64 / 100.0 * drop as f64 / 250.0;
                let f_node = 1.9 - self.p.tm_nodes as f64 / 100.0 * share;
                let mut t = self.soft_ms * f_stab * f_drop.max(0.6) * f_node.max(0.4) * f_surp;
                if self.root_moves.len() == 1 {
                    t = t.min(50.0);
                }
                if self.elapsed() >= t.min(self.hard_ms) {
                    break;
                }
            }
            if l.score.abs() >= MATE_BOUND && !lim.infinite {
                // A forced mate well inside the searched depth will not get better.
                let plies = MATE - l.score.abs();
                if depth > 2 * plies + 6 {
                    break;
                }
            }
        }
        if self.sh.number.load(Relaxed) == self.number {
            self.sh.counters[self.id].0.store(self.nodes, Relaxed);
        }
        if self.p.tm_surp != 0 {
            if let [first, reply, ..] = self.lines[0].pv[..] {
                let mut c = *p;
                c.make(first);
                if c.is_legal(reply) {
                    c.make(reply);
                    self.expect = c.key;
                }
            }
        }
    }

    fn report(&self) {
        self.sh.counters[self.id].0.store(self.nodes, Relaxed);
        let ms = self.elapsed().max(1.0);
        let nodes = self.sh.total_nodes();
        let full = self.sh.tt.hashfull();
        for (i, l) in self.lines.iter().enumerate() {
            if l.mv.is_none() || l.pv.is_empty() {
                continue;
            }
            let sc = if l.score.abs() >= MATE_BOUND {
                let n = (MATE - l.score.abs() + 1) / 2;
                format!("mate {}", if l.score > 0 { n } else { -n })
            } else {
                format!("cp {}", l.score)
            };
            let pv: Vec<String> = l.pv.iter().map(|m| m.uci()).collect();
            let multi = if self.multipv > 1 { format!(" multipv {}", i + 1) } else { String::new() };
            println!(
                "info depth {} seldepth {}{multi} score {sc} nodes {nodes} nps {} hashfull {full} time {} pv {}",
                l.depth,
                self.seldepth,
                (nodes as f64 * 1000.0 / ms) as u64,
                ms as u64,
                pv.join(" ")
            );
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is left on a clock after so many moves that each take the normal time, and `lag` ms on
    /// the way to the board and back.
    fn clock_after(moves: u16, base: f64, inc: u64, lag: f64) -> f64 {
        crate::init();
        let mut s = Searcher::new(0, Arc::new(Shared::new(1, 1)));
        let (mut p, mut t) = (Position::start(), base);
        for n in 0..moves {
            p.ply = 2 * n;
            s.lim = Limits { time: [Some(t as u64); 2], inc: [inc; 2], ..Limits::default() };
            s.set_time(&p);
            t -= s.soft_ms.min(s.hard_ms) + lag;
            if t < 0.0 {
                break;
            }
            t += inc as f64;
        }
        t
    }

    /// A move needs 10 to 15 ms to reach the board and come back. Without an increment this has to be
    /// put aside for the moves still to come as well, or the clock runs out in a long game.
    #[test]
    fn a_clock_without_increment_lasts() {
        for base in [10e3, 60e3, 600e3] {
            assert!(clock_after(120, base, 0, 12.0) > 0.0, "{base} ms without increment");
        }
        assert!(clock_after(200, 60e3, 0, 12.0) > 0.0);
        assert!(clock_after(200, 5e3, 50, 25.0) > 0.0);
    }

    /// With the usual increments the first move gets clock / (tm_div / 10) and tm_incr percent of the increment, tm_base percent of both: with version 19's numbers clock / 27 + 3/4 of the increment.
    #[test]
    fn normal_time_with_increment() {
        crate::init();
        let mut s = Searcher::new(0, Arc::new(Shared::new(1, 1)));
        for (base, inc) in [(5000, 50), (60_000, 600), (180_000, 2000)] {
            s.lim = Limits { time: [Some(base); 2], inc: [inc; 2], ..Limits::default() };
            s.set_time(&Position::start());
            let part = |percent: i32| percent as f64 / 100.0;
            let want = ((base - 20) as f64 / (s.p.tm_div as f64 / 10.0) + part(s.p.tm_incr) * inc as f64) * part(s.p.tm_base);
            assert!((s.soft_ms - want).abs() < 1e-6, "{base}+{inc}: {} and not {want}", s.soft_ms);
        }
    }
    /// A lead on the clock: twice the other's clock gives the full share more, half of it as much less, an equal clock nothing.
    #[test]
    fn a_lead_on_the_clock() {
        crate::init();
        let mut s = Searcher::new(0, Arc::new(Shared::new(1, 1)));
        let mut soft = |lead: i32, mine: u64, theirs: u64| {
            s.p.tm_lead = lead;
            s.lim = Limits { time: [Some(mine), Some(theirs)], inc: [50; 2], ..Limits::default() };
            s.set_time(&Position::start());
            s.soft_ms
        };
        let plain = soft(0, 4000, 1000);
        assert!(soft(20, 4000, 4000) == plain && soft(0, 4000, 9000) == plain);
        for (theirs, factor) in [(1000, 1.2), (2000, 1.2), (8000, 0.8), (90000, 0.8)] {
            assert!((soft(20, 4000, theirs) / plain - factor).abs() < 1e-9, "{theirs}");
        }
    }

    /// After the expected reply less time, after another one more, on a clock that counts positions; and off, nothing at all.
    #[test]
    fn a_surprise() {
        crate::init();
        let (start, mut used) = (Position::start(), Vec::new());
        for (surp, foreseen) in [(0, true), (0, false), (60, true), (60, false)] {
            let mut s = Searcher::new(0, Arc::new(Shared::new(4, 1)));
            s.quiet_output = true;
            s.p.tm_surp = surp;
            // The other numbers of the clock as they were when this test was written: it asks about the surprise and nothing else.
            for (k, v) in [("tm_div", 270), ("tm_slope", 15), ("tm_incr", 75), ("tm_least", 3), ("tm_stab", 7), ("tm_nodes", 135), ("tm_drop", 100), ("tm_base", 100), ("tm_hard", 450)] {
                assert!(s.p.set(k, v));
            }
            // And rounds of one ply, where the engine knows larger steps.
            let _ = s.p.set("leap", 1);
            let lim = Limits { time: [Some(20_000); 2], inc: [200; 2], per_ms: 100, ..Limits::default() };
            s.go(&start, &[start.key], &lim, Clock::now());
            let pv = s.lines[0].pv.clone();
            assert!(pv.len() > 1);
            let mut p = start;
            p.make(pv[0]);
            let other = *p.legal_moves().as_slice().iter().find(|m| **m != pv[1]).unwrap();
            let expected = s.expect;
            p.make(if foreseen { pv[1] } else { other });
            assert_eq!(expected, if surp == 0 { 0 } else if foreseen { p.key } else { expected });
            assert!(foreseen || expected != p.key);
            // The same position from empty tables, only the expectation differs.
            s.sh.tt.clear();
            s.new_game();
            s.expect = expected;
            s.go(&p, &[p.key], &lim, Clock::now());
            used.push(s.nodes);
        }
        assert!(used[2] < used[0] && used[3] > used[1], "{used:?}");
    }
}
