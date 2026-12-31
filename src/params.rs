//! Every tunable number of the search in one place. The first values were rounded
//! from memory of strong engines, above all Stockfish; games of BOJE against itself
//! then tuned those that matter. All of them are UCI options when the engine runs
//! with BOJE_TUNE=1.

macro_rules! params {
    ($($name:ident = $def:expr, $min:expr, $max:expr;)*) => {
        #[derive(Clone, Debug, PartialEq)]
        pub struct Params { $(pub $name: i32,)* }
        /// The values that BOJE plays with.
        pub const DEFAULT: Params = Params { $($name: $def,)* };
        impl Default for Params {
            fn default() -> Self { DEFAULT }
        }
        pub const INFO: &[(&str, i32, i32, i32)] = &[$((stringify!($name), $def, $min, $max),)*];
        impl Params {
            pub fn set(&mut self, name: &str, v: i32) -> bool {
                match name { $(stringify!($name) => { self.$name = v; true })* _ => false }
            }
            pub fn get(&self, name: &str) -> Option<i32> {
                match name { $(stringify!($name) => Some(self.$name),)* _ => None }
            }
            /// These values with some of them replaced, worked out by the compiler.
            pub const fn with(mut self, changes: &[(&str, i32)]) -> Params {
                let mut i = 0;
                while i < changes.len() {
                    let mut found = false;
                    $(if same(changes[i].0, stringify!($name)) {
                        self.$name = changes[i].1;
                        found = true;
                    })*
                    assert!(found, "unknown parameter");
                    i += 1;
                }
                self
            }
            /// The same from a text with lines `name=value`; `#` starts a comment.
            pub const fn with_text(mut self, text: &str) -> Params {
                let t = text.as_bytes();
                let mut i = 0;
                while i < t.len() {
                    // The line ends at `end`; what counts ends at `stop`.
                    let (mut end, mut stop, mut eq) = (i, t.len(), t.len());
                    while end < t.len() && t[end] != b'\n' {
                        if t[end] == b'#' && stop == t.len() {
                            stop = end;
                        }
                        if t[end] == b'=' && eq == t.len() && stop == t.len() {
                            eq = end;
                        }
                        end += 1;
                    }
                    if stop > end {
                        stop = end;
                    }
                    if eq < stop {
                        let (mut v, mut k, mut digits) = (0i32, eq + 1, 0);
                        let minus = k < stop && t[k] == b'-';
                        if minus {
                            k += 1;
                        }
                        while k < stop && t[k].is_ascii_digit() {
                            v = v * 10 + (t[k] - b'0') as i32;
                            k += 1;
                            digits += 1;
                        }
                        while k < stop {
                            assert!(t[k] == b' ' || t[k] == b'\r', "not a number");
                            k += 1;
                        }
                        assert!(digits > 0, "not a number");
                        let mut found = false;
                        $(if within(t, i, eq, stringify!($name)) {
                            self.$name = if minus { -v } else { v };
                            found = true;
                        })*
                        assert!(found, "unknown parameter");
                    }
                    i = end + 1;
                }
                self
            }
        }
    };
}

params! {
    // Reverse futility
    rfp_depth = 9, 3, 14;
    rfp_mul = 83, 30, 180;
    rfp_imp = 78, 0, 180;
    rfp_worse = 19, 0, 80;
    rfp_ret = 22, 0, 64;
    // Part of the margin that does not grow with the depth, and more of it at nodes that are not
    // expected to cut
    rfp_base = 0, 0, 200;
    rfp_all = 0, -200, 300;
    rfp_corr = 29, 0, 128;
    // Razoring
    razor_base = 339, 100, 800;
    razor_mul = 194, 80, 500;
    razor_depth = 6, 1, 10;
    // Null move
    nmp_base = 4, 2, 6;
    nmp_div = 2, 2, 7;
    nmp_eval = 196, 80, 500;
    nmp_margin = 199, 0, 400;
    nmp_slope = 22, 0, 60;
    nmp_verify = 15, 8, 24;
    // ProbCut
    pc_margin = 222, 80, 400;
    pc_imp = 40, 0, 150;
    pc_depth = 5, 3, 9;
    pc_red = 5, 3, 7;
    // A capture must win this share, in percent, of what the evaluation is short of the margin. Exchange
    // values are smaller than the evaluation's (a pawn is 100 there, 200 to 390 here), so 100 is too much
    pc_see = 119, 0, 150;
    // Late move pruning, in 1/64 of a move
    lmp_base = 264, 60, 500;
    lmp_mul = 75, 20, 140;
    // Futility for quiets
    fp_depth = 9, 4, 14;
    fp_base = 102, 20, 300;
    fp_mul = 111, 40, 220;
    fp_hist = 77, 0, 200;
    // Futility for captures
    cfp_base = 203, 60, 500;
    cfp_mul = 170, 80, 450;
    // SEE pruning
    see_quiet = 18, 8, 70;
    see_noisy = 108, 40, 220;
    see_nhist = 0, 0, 128;
    // History pruning
    hp_mul = 5729, 1000, 12000;
    // Late move reductions, 1024 = one ply
    lmr_q_base = 829, 200, 1800;
    lmr_q_mul = 448, 250, 800;
    lmr_n_base = 183, -400, 1200;
    lmr_n_mul = 355, 100, 700;
    lmr_pv = 948, 0, 2400;
    lmr_cut = 1521, 0, 3200;
    lmr_imp = 656, 0, 1600;
    lmr_ttcap = 582, 0, 2000;
    lmr_check = 653, 0, 2000;
    lmr_cutoffs = 855, 0, 2000;
    lmr_killer = 939, 0, 2400;
    lmr_hist = 16912, 3000, 30000;
    lmr_nhist = 12534, 3000, 30000;
    lmr_corr = 8, 0, 24;
    lmr_deeper = 41, 5, 150;
    lmr_shallow = 11, 0, 40;
    lmr_all = 0, -1024, 2048;
    lmr_ttdepth = 0, -1024, 1536;
    // Extra ply for the whole node when the hash move is singular
    se_node = 0, 0, 16;
    lmr_worse = 0, -1024, 1024;
    // Hindsight
    hind_down = 164, 40, 500;
    hind_hist = 9, 0, 40;
    hind_up = 2, 1, 9;
    iir_depth = 4, 2, 12;
    alpha_red = 1, 0, 4;
    tt_node = 0, 0, 1;
    // Singular extensions
    se_depth = 7, 4, 10;
    se_mul = 88, 20, 200;
    se_double = 19, 0, 90;
    se_triple = 127, 30, 300;
    // Quiescence
    qs_fut = 156, 60, 400;
    qs_see = 65, 0, 200;
    qs_moves = 4, 1, 9;
    // Aspiration
    asp_delta = 21, 5, 50;
    // Rounds of thinking: from depth `leap_from` on each one goes `leap` plies deeper than the last (own, see `think`)
    leap = 1, 1, 8;
    leap_from = 6, 1, 120;
    // History bonuses
    hb_mul = 162, 60, 400;
    hb_max = 2241, 600, 4000;
    hm_mul = 251, 60, 500;
    hm_max = 989, 500, 4000;
    prior_mul = 155, 0, 300;
    // Ordering weights, 64 = 1.0
    ord_main = 63, 16, 160;
    ord_c1 = 66, 16, 160;
    ord_c2 = 69, 16, 160;
    ord_c4 = 26, 0, 128;
    ord_c6 = 0, 0, 128;
    ord_pawn = 70, 0, 160;
    ord_threat = 8851, 0, 24000;
    ord_check = 10497, 0, 24000;
    // Aggressive style, see style.rs
    agg_king = 0, 0, 400;
    agg_keep = 0, 0, 400;
    agg_sac = 0, 0, 300;
    agg_draw = 0, 0, 300;
    // Extra table for the first plies below the root
    ord_low = 0, 0, 256;
    // Evaluation scale by material left on the board, 1024 = 1.0
    mat_base = 1024, 600, 1200;
    mat_mul = 0, -200, 400;
    // Correction history weights, out of 512
    cor_pawn = 37, 0, 120;
    cor_np = 29, 0, 120;
    cor_minor = 29, 0, 120;
    cor_major = 35, 0, 120;
    cor_cont = 28, 0, 120;
    // Further search ideas. Unless noted, 0 is exactly off and the effect grows with the
    // value, so that tuning can shrink an idea to nothing.
    //
    // Cut without a search: the hash table holds a lower bound at least 1000 - ttc above
    // beta, from a search at most ttc_gap plies shallower
    ttc = 0, 0, 1000;
    ttc_gap = 4, 1, 8;
    // A node that fails low below a node of the principal variation is stored as part of
    // it, if its depth is at least 17 - ttpv_up
    ttpv_up = 0, 0, 16;
    // With relations a cheap look comes first (without them). It is enough if its value lies further than this outside the window:
    // in the capture search, in nodes of depth 1 to 3, in deeper ones.
    look_qs = 250, 0, 3000;
    look_low = 250, 0, 3000;
    look_deep = 200, 0, 3000;
    // `improving` also when the evaluation is 400 - imp_beta above beta
    imp_beta = 0, 0, 500;
    // A hash move from a search 17 - iir_gap plies shallower counts as none for the
    // depth reduction
    iir_gap = 0, 0, 15;
    // Late move pruning, change of the limit in 1/64: when the opponent's last move made
    // things worse for him; by the evaluation minus alpha (full effect at 400)
    lmp_worse = 0, -32, 64;
    lmp_eval = 0, 0, 96;
    // Singular extensions: double and triple also in PV nodes, with 200 - se_pv extra
    // margin; extra margin for a double extension of a capture; triple also for
    // captures, with 200 - se_tnoisy extra margin; double extensions in one line
    se_pv = 0, 0, 200;
    se_dnoisy = 0, -40, 100;
    se_tnoisy = 0, 0, 200;
    se_limit = 12, 2, 30;
    // Plies taken off a hash move that is not singular: it beats beta, or a cut node
    se_neg_tt = 3, 0, 5;
    se_neg_cut = 2, 0, 4;
    // Reductions: less with a wide window (against the window at the root); more in cut
    // nodes without a hash move; per natural logarithm of the move number; less in PV
    // lines whose hash score beats alpha; less when the evaluation is above alpha and
    // more when below (full effect at 400)
    lmr_delta = 0, 0, 2000;
    lmr_cutnt = 52, 0, 2000;
    lmr_q_m = 0, -600, 600;
    lmr_ttpv = 0, 0, 2000;
    lmr_eval = 0, 0, 2000;
    // Aspiration window from the recent changes of the score, 64 = entirely
    asp_swing = 0, 0, 128;
    // The history sum of the opponent's last quiet move: after a move with a good record
    // reduce more
    lmr_phist = 0, -1000, 1000;
    // Fractions of a ply: rounded by a hash of the position, which keeps the average (1024),
    // instead of cut off (0)
    lmr_frac = 0, 0, 1024;
    // Quiet moves with a real threat (they attack something worth more or undefended, from a
    // square that nothing cheaper attacks): ordering, reduction, margin for futility
    thr_ord = 0, 0, 24000;
    thr_lmr = 0, 0, 2000;
    thr_fut = 0, 0, 600;
    // Ordering: history entries that were never touched count this much less than zero
    ord_new = 0, 0, 10000;
    // The opponent's last move: penalty if it was quiet, one of his first two choices, and is
    // refuted; bonus for a capture that no reply answers; more bonus for a quiet move that no
    // reply answers if it came late, in deep nodes, or if we fall short of our evaluation
    // (in percent)
    early_mul = 0, 0, 300;
    prior_cap = 0, 0, 300;
    prior_late = 0, 0, 200;
    prior_deep = 0, 0, 200;
    prior_gap = 0, 0, 200;
    // Move statistics fade between the moves of a game, share lost in 1/64
    fade_main = 0, 0, 64;
    fade_cont = 0, 0, 64;
    fade_cap = 0, 0, 64;
    fade_pawn = 0, 0, 64;
    // Time management, percent
    tm_base = 100, 50, 200;
    tm_stab = 7, 0, 14;
    tm_drop = 100, 0, 300;
    tm_nodes = 135, 0, 250;
    // Normal time for a move: clock / (tm_div / 10 - tm_slope / 100 * move number)
    // plus tm_incr percent of the increment, never more than tm_hard percent of it.
    // tm_mtg: percent of the normal time when a number of moves is prescribed.
    tm_div = 270, 150, 600;
    tm_slope = 15, -30, 140;
    tm_incr = 75, 30, 120;
    tm_hard = 450, 150, 900;
    tm_mtg = 100, 50, 250;
    // Without an increment the clock is made to last for at least this many moves.
    tm_dead = 35, 0, 90;
    // Every move costs the lag of the board as well. What the increments do not give back of it is kept in
    // reserve for this many moves.
    tm_lag = 25, 0, 100;
    // Added to the static value where the quiescence search may stand pat: the right to move.
    leaf_up = 0, -100, 200;
    // Corrections of small flaws, 1 = on:
    // "I can repeat" only if the man that would move back is my own. Without it three moves of the
    // opponent that add up to one (Ra1-a2-b2-b1) count as a repetition within my reach.
    rep_own = 1, 0, 1;
    // A node that can repeat a position is worth at least the draw, also when the repeating move
    // was pruned or, in the capture search, never tried.
    rep_floor = 1, 0, 1;
    // No "every reply failed" bonus for the opponent's last move inside a singular search, where
    // the best reply is left out on purpose.
    prior_sing = 0, 0, 1;
    // A bare king may take anything in the capture search: "victim x 2" cannot lift -12,000.
    qs_lone = 0, 0, 1;
    // Moves skipped by futility count with the value that was shown for them, as in the capture search.
    fut_floor = 0, 0, 1;
    // A hash entry whose move is illegal belongs to another position: do not take its evaluation and depth either.
    tt_ill = 0, 0, 1;
    // --- Numbers that once stood in the code itself, and small ideas. With the values given here none of them changes the search. In
    // brackets where an idea comes from: own = thought of here; memory = the AI that wrote this knew it, mostly from engines of
    // Stockfish's school; public = read, with its source.
    // The evaluation fades with the fifty-move counter: (r50_len - counter) / r50_len
    r50_len = 220, 110, 800;
    // A result at or above beta is drawn back towards beta: weight of beta, 64 = as much as one ply (main search), as much as the result (capture search)
    hi_beta = 64, 0, 256;
    qs_beta = 64, 0, 256;
    // Taken off every bonus and malus of the move statistics
    bonus_off = 60, -300, 500;
    // More than so many cuts below: reduce more
    cutoff_n = 2, 0, 6;
    // Share of a bonus that the statistics of the move four plies back get, and those of the opponent's last move by square, in 1/64
    c4_learn = 32, 0, 128;
    prev_half = 32, 0, 128;
    // The correction tables learn difference x depth / cor_rate
    cor_rate = 8, 2, 40;
    // Deepest reduced depth for pruning by statistics (quiet moves) and by futility (captures)
    hp_depth = 5, 0, 14;
    cfp_depth = 6, 0, 16;
    // Is it the only good move? The hash result may be so many plies shallower; the test is searched with this share of the depth, in 1/64; more margin a ply at nodes that once were on the main line
    se_ttd = 3, 0, 6;
    se_half = 32, 12, 56;
    se_ttpv = 0, -80, 200;
    // Window at the root: score / asp_by wider; growth after a miss in 1/64; after a miss below the upper bound comes down to this point between the bounds, in 1/64
    asp_by = 90, 20, 1000;
    asp_grow = 32, 4, 192;
    asp_mid = 32, 0, 64;
    // Null move: at most so many plies more for a good evaluation
    nmp_cap = 3, 0, 8;
    // Captures: worth of the victim in their order; how much a good record may forgive in the exchange (more = less)
    mvv = 24, 4, 96;
    good_cap = 48, 8, 1000;
    // Up to this depth later moves get less depth once a move has raised alpha
    alpha_to = 14, 3, 60;
    // Moves at the root, after the first, that are never reduced
    root_full = 1, 0, 8;
    // A reduced move that looked good and then failed gets a malus (memory)
    post_bad = 0, 0, 400;
    // A move that beats beta by 1000 - bonus_far or more is praised like one ply deeper (memory)
    bonus_far = 0, 0, 1000;
    // Late move pruning waits longer on the main line (memory)
    lmp_pv = 0, -32, 256;
    // Reductions by how much our evaluation has risen in two plies, full effect at 200 (memory)
    lmr_rise = 0, -2000, 3000;
    // Where the evaluation has been corrected a lot: wider futility margin (own), double extension sooner (memory)
    fp_corr = 0, -64, 256;
    se_corr = 0, -64, 256;
    // A cut node without a hash move and at least 17 - iir_two plies loses two plies instead of one (memory)
    iir_two = 0, 0, 14;
    // Reductions below zero may lengthen moves off the main line too (memory)
    lmr_ext = 0, 0, 1;
    // Captures that lose material are reduced more (own; the order knows them, the reduction did not)
    lmr_bad = 0, -1024, 3000;
    // Of the quiet moves that were tried in vain the later ones get a smaller malus (memory)
    malus_less = 0, 0, 64;
    // The record of a quiet move, for pruning and reductions, counts the move four plies back too, in 1/64 (memory)
    hist_c4 = 0, 0, 128;
    // The first move of a node on the main line gets one ply more if it gives check or takes back, and loses nothing (public: Shannon 1950 names both as forcing moves)
    chk_ext = 0, 0, 1;
    recap_ext = 0, 0, 1;
    // The tables of the moves' records begin a game with this value instead of 0: an unknown move counts less than a middling one (memory; ord_new did the same at a cost of 6.7% speed, this is free)
    init_cont = 0, -6000, 3000;
    init_pawn = 0, -6000, 3000;
    init_cap = 0, -6000, 3000;
    // Centre of the first window: last score, or so much (in 1/64) towards the running mean of the scores (memory; measured: scores swing back after a jump)
    asp_avg = 0, 0, 96;
    // A quiet move that takes back our last one is reduced more (own)
    undo = 0, -1024, 4000;
    // Quiet moves that take a man away from a cheaper attacker, and pawns that reach the sixth or seventh rank, are reduced less (own; memory)
    esc_lmr = 0, -1024, 3000;
    push_lmr = 0, -1024, 3000;
    // Reductions at nodes where every move is expected to fail: more after many cuts below; all of them larger, the more so the less depth is left (memory)
    cutoff_all = 0, -1024, 3000;
    all_scale = 0, -128, 1024;
    // Captures are reduced less the more they take, by so much for each pawn's worth (memory)
    lmr_vic = 0, -100, 800;
    // A stored "good enough" ends a node only if it comes from a search at least one ply deeper (memory)
    tt_high = 0, 0, 1;
    // The change of the evaluation after the opponent's quiet move also goes into the records by pawn structure, share in 1/64 (memory)
    hind_more = 0, 0, 128;
    // Reverse futility also at nodes that once were on the main line, with 1000 - rfp_pv more margin (own)
    rfp_pv = 0, 0, 1000;
    // --- RULES SWITCHED OFF (the habit of testing whether a rule can go: Stockfish's testers; many at once by lot: Fisher 1935). 1 = the rule is gone.
    // No killer move; no cut because several moves would do; no praise for a quiet hash move that cuts; no bonus after a second look that cuts
    no_killer = 0, 0, 1;
    no_multicut = 0, 0, 1;
    no_ttpraise = 0, 0, 1;
    no_postbonus = 0, 0, 1;
    // No records by pawn structure at all (order: ord_pawn=0 as well)
    no_pawnhist = 0, 0, 1;
    // A draw is worth exactly nothing, without the little dice
    no_dice = 0, 0, 1;
    // The depth at the root is not taken back while the score rises
    asp_keep = 0, 0, 1;
    // Nobody remembers that a position once stood on the main line
    no_ttpv = 0, 0, 1;
    // Passing is tried at every node, not only where a cut is expected
    nmp_any = 0, 0, 1;
    // A quiet move that cuts at once at depth 1 is praised like any other
    quick_cut = 0, 0, 1;
    // Late moves are given up at the same number, improving or not (the mean of both)
    lmp_same = 0, 0, 1;
    // What keeps the mean reduction the same when one of its terms goes
    lmr_sa = 0, -2000, 2000;
    lmr_sb = 0, -2000, 2000;
    lmr_sc = 0, -2000, 2000;
    // Three more tables of corrections, weights as those of the others (28 to 37): by the files with passed pawns, by the pawns before the kings, by the men that hang (see keys.rs)
    cor_pass = 0, 0, 120;
    cor_shield = 0, 0, 120;
    cor_tens = 0, 0, 120;
    // Percent more time after a reply that was not the expected one, and four fifths of that less after the expected one (public: Triumviratus 9.0, Coda, autumn 2026)
    tm_surp = 0, 0, 100;
    // Percent more time with twice the opponent's clock or more, as much less with half of it (public: Stockfish test 7113, September 2026)
    tm_lead = 0, 0, 100;
    // The clock is never shared out over fewer moves than this
    tm_least = 3, 2, 40;
}

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i == a.len() && i == b.len()
}

/// Is t[from..to] the name?
const fn within(t: &[u8], from: usize, to: usize, name: &str) -> bool {
    let n = name.as_bytes();
    let mut i = 0;
    while i < n.len() && from + i < to && t[from + i] == n[i] {
        i += 1;
    }
    i == n.len() && from + i == to
}

/// Sets of values that the compiler knows: the default ones, those of the aggressive
/// style, and those for very short searches (`quick`). For each of them the search is compiled
/// once more with these numbers in place of the parameters (`Tuned`), and `Searcher::go` runs
/// that version when the parameters have exactly these values. It visits the same nodes, about 6% faster: divisions by a
/// parameter become shifts, switched-off ideas and their table lookups disappear.
/// A new parameter costs nothing as long as its default switches the idea off.
pub const KNOWN_SETS: usize = 3;
pub static KNOWN: [Params; KNOWN_SETS] =
    [DEFAULT, DEFAULT.with(crate::style::AGGRESSIVE), DEFAULT.with_text(include_str!("quick.txt"))];

/// The number (from 1) of the known set that `p` is equal to, or 0. Always 0 when the
/// engine runs with BOJE_TUNE=1: then parameters are being compared, perhaps at equal
/// time, and a changed value must not cost speed against an unchanged one.
pub fn known_set(p: &Params) -> usize {
    static TUNING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TUNING.get_or_init(|| std::env::var("BOJE_TUNE").is_ok_and(|v| v == "1")) {
        return 0;
    }
    KNOWN.iter().position(|k| k == p).map_or(0, |i| i + 1)
}

/// The parameters of a searcher. `Tuned<0>` holds values that can be changed. `Tuned<1>`,
/// `Tuned<2>` ... are the same thing in memory, but reading through them gives the
/// constants of the known set of that number, whatever is stored.
#[derive(Clone, Debug)]
#[repr(transparent)]
pub struct Tuned<const SET: usize>(Params);

impl<const SET: usize> std::ops::Deref for Tuned<SET> {
    type Target = Params;
    #[inline(always)]
    fn deref(&self) -> &Params {
        match SET {
            0 => &self.0,
            n => &KNOWN[n - 1],
        }
    }
}

impl std::ops::DerefMut for Tuned<0> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Params {
        &mut self.0
    }
}

impl Default for Tuned<0> {
    fn default() -> Self {
        Tuned(DEFAULT)
    }
}

/// Settings for very short searches (self-play and labels), tuned at 20,000 nodes:
/// +33 Elo there and at 2,000 nodes, but nothing at 80,000. Not for real games.
pub fn quick() -> Params {
    KNOWN[2].clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The compiler reads quick.txt as a program would at run time.
    #[test]
    fn quick_as_before() {
        let mut p = Params::default();
        for l in include_str!("quick.txt").lines() {
            if let Some((k, v)) = l.split('#').next().unwrap().trim().split_once('=') {
                assert!(p.set(k, v.parse().expect("number")), "unknown parameter {k}");
            }
        }
        assert!(p == quick() && p != DEFAULT);
    }

    /// Every number that is played lies within the range that is given for it.
    #[test]
    fn values_within_their_ranges() {
        let bad: Vec<String> = KNOWN.iter().flat_map(|k| INFO.iter().filter(|x| !(x.2..=x.3).contains(&k.get(x.0).unwrap()))).map(|x| format!("{x:?}")).collect();
        assert!(bad.is_empty(), "{bad:?}");
    }
}
