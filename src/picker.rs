//! Staged move ordering: hash move, good captures, killer, quiets, bad captures.

use crate::history::*;
use crate::params::Tuned;
use crate::position::{NodeInfo, Position, SEE_VAL};
use crate::types::*;
use std::mem::MaybeUninit;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Tt,
    GenNoisy,
    Noisy,
    Killer,
    GenQuiet,
    Quiet,
    Bad,
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// All moves.
    Main,
    /// Captures and promotions only.
    Noisy,
    /// Captures whose exchange value reaches the threshold.
    ProbCut,
}

/// Rows of the continuation history that apply at a node.
#[derive(Clone, Copy)]
pub struct Ctx {
    pub c1: usize,
    pub c2: usize,
    pub c4: usize,
    pub c6: usize,
    pub pawn: usize,
    pub ply: usize,
}

/// With AVX2 or AVX-512 a score is kept as score * 256 + 255 - index: then the largest one also says
/// which move it belongs to, and the first one wins among equals.
const INDEXED: bool = cfg!(any(target_feature = "avx512f", target_feature = "avx2"));
/// With the instructions of the fast captures the best score of a list is known as soon as the list is written: nobody has to read back
/// what has just been stored in small pieces.
const FORESEEN: bool = cfg!(all(target_feature = "bmi2", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "avx512vbmi2", target_feature = "avx512bitalg"));
/// No score of any move: the best one is not known.
const NOT_KNOWN: i32 = i32::MIN;
/// Room for all moves of a position; the vector code writes whole registers.
const ROOM: usize = if INDEXED { 256 + 64 } else { 256 };

pub struct Picker {
    /// Only entries below `n` are ever read.
    m: [MaybeUninit<Move>; ROOM],
    s: [MaybeUninit<i32>; ROOM],
    n: usize,
    cur: usize,
    bad: usize,
    bad_cur: usize,
    stage: Stage,
    mode: Mode,
    tt: Move,
    killer: Move,
    see: i32,
    pub skip_quiets: bool,
    /// See `Position::prey`; found out when first needed.
    prey: Option<[Bb; 6]>,
}

impl Picker {
    pub fn new(mode: Mode, tt: Move, killer: Move, see: i32) -> Picker {
        Picker {
            m: [const { MaybeUninit::uninit() }; ROOM],
            s: [const { MaybeUninit::uninit() }; ROOM],
            n: 0,
            cur: 0,
            bad: 0,
            bad_cur: 0,
            stage: if tt.is_some() { Stage::Tt } else { Stage::GenNoisy },
            mode,
            tt,
            killer: if killer == tt { Move::NONE } else { killer },
            see,
            skip_quiets: mode != Mode::Main,
            prey: None,
        }
    }

    #[inline(always)]
    fn mv(&self, i: usize) -> Move {
        debug_assert!(i < self.n);
        unsafe { self.m.get_unchecked(i).assume_init() }
    }
    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    #[inline(always)]
    fn score(&self, i: usize) -> i32 {
        debug_assert!(i < self.n);
        unsafe { self.s.get_unchecked(i).assume_init() }
    }

    #[inline(always)]
    fn append<const N: bool, const Q: bool>(&mut self, p: &Position) -> usize {
        let mut l = MoveList::new();
        p.generate::<N, Q>(&mut l);
        let start = self.n;
        for &mv in l.as_slice() {
            if mv != self.tt && (N || mv != self.killer) {
                self.m[self.n].write(mv);
                self.n += 1;
            }
        }
        start
    }

    /// Notes the score of move i.
    #[inline(always)]
    fn rate(&mut self, i: usize, score: i32) {
        self.s[i].write(if INDEXED { score * 256 + 255 - i as i32 } else { score });
    }

    /// First index with the highest score among the remaining moves.
    #[cfg(target_feature = "avx512f")]
    #[inline(always)]
    fn argmax(&self) -> (usize, i32) {
        use core::arch::x86_64::*;
        let left = self.n - self.cur;
        debug_assert!(left > 0 && self.n <= 256);
        // SAFETY: reads only scores of the `left` remaining moves, which have been written.
        unsafe {
            let first = (self.s.as_ptr() as *const i32).add(self.cur);
            let some = ((1u32 << left.min(16)) - 1) as __mmask16;
            let mut top = _mm512_mask_loadu_epi32(_mm512_set1_epi32(i32::MIN), some, first);
            // The last register overlaps the one before, so nothing is left over.
            let mut i = 16;
            while i < left {
                top = _mm512_max_epi32(top, _mm512_loadu_si512(first.add(i.min(left - 16)) as *const _));
                i += 16;
            }
            let v = _mm512_reduce_max_epi32(top);
            (255 - (v & 255) as usize, v >> 8)
        }
    }

    /// The same with registers of eight scores. Behind the last score there are eight that are smaller than
    /// any other (see `close`), so nobody has to look where the list ends within a register.
    #[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
    #[inline(always)]
    fn argmax(&self) -> (usize, i32) {
        use core::arch::x86_64::*;
        debug_assert!(self.cur < self.n && self.n <= 256);
        // SAFETY: reads the scores of the remaining moves and at most seven of those behind them, all written.
        unsafe {
            let first = (self.s.as_ptr() as *const i32).add(self.cur);
            let mut top = _mm256_loadu_si256(first as *const _);
            for i in (8..self.n - self.cur).step_by(8) {
                top = _mm256_max_epi32(top, _mm256_loadu_si256(first.add(i) as *const _));
            }
            let top = _mm_max_epi32(_mm256_castsi256_si128(top), _mm256_extracti128_si256::<1>(top));
            let top = _mm_max_epi32(top, _mm_shuffle_epi32::<0b01_00_11_10>(top));
            let top = _mm_max_epi32(top, _mm_shuffle_epi32::<0b10_11_00_01>(top));
            let v = _mm_cvtsi128_si32(top);
            (255 - (v & 255) as usize, v >> 8)
        }
    }

    /// Ends the list of scores, see `argmax`.
    #[inline(always)]
    fn close(&mut self) {
        #[cfg(all(target_feature = "avx2", not(target_feature = "avx512f")))]
        for x in &mut self.s[self.n..self.n + 8] {
            x.write(i32::MIN);
        }
    }

    #[cfg(not(any(target_feature = "avx512f", target_feature = "avx2")))]
    #[inline(always)]
    fn argmax(&self) -> (usize, i32) {
        let mut b = self.cur;
        let mut v = self.score(b);
        for i in self.cur + 1..self.n {
            let x = self.score(i);
            if x > v {
                v = x;
                b = i;
            }
        }
        (b, v)
    }

    /// The quiet move that will come next, if there is one.
    #[inline(always)]
    pub fn next_quiet(&self) -> Option<Move> {
        (self.stage == Stage::Quiet && self.cur < self.n).then(|| self.mv(self.argmax().0))
    }

    /// Swap the best remaining move to the front and return it.
    /// `known`: the best score as it is kept, or NOT_KNOWN.
    #[inline(always)]
    fn best(&mut self, known: i32) -> (Move, i32) {
        let (b, v) = if FORESEEN && known != NOT_KNOWN { ((255 - (known & 255)) as usize, known >> 8) } else { self.argmax() };
        self.m.swap(b, self.cur);
        self.s.swap(b, self.cur);
        if INDEXED {
            // The move that went to b has a new index.
            // SAFETY: b < n, so this score has been written.
            let x = unsafe { self.s[b].assume_init() };
            self.s[b].write(x & !255 | 255 - b as i32);
        }
        let mv = self.mv(self.cur);
        self.cur += 1;
        (mv, v)
    }

    /// Generates and scores the captures and promotions. Like `gen_quiets` a function of
    /// its own and not a part of `next`: that one is called for every move, and the
    /// compiler would do the preparations for these loops at each call. Both return the best score if they know it.
    #[inline(never)]
    fn gen_noisy<const SET: usize>(&mut self, p: &Position, h: &Hist, c: &Ctx, ni: &NodeInfo, w: &Tuned<SET>) -> i32 {
        if !self.skip_quiets {
            // The captures come first, which gives these rows time to arrive.
            h.prefetch_quiets(p.stm as usize, c);
        }
        #[cfg(all(target_feature = "bmi2", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "avx512vbmi2", target_feature = "avx512bitalg"))]
        if let Some(best) = self.gen_noisy_fast(p, h, ni, w) {
            return best;
        }
        let _ = ni;
        self.gen_noisy_plain(p, h, w);
        NOT_KNOWN
    }

    #[inline(always)]
    fn gen_noisy_plain<const SET: usize>(&mut self, p: &Position, h: &Hist, w: &Tuned<SET>) {
        self.append::<true, false>(p);
        for i in 0..self.n {
            let mv = self.mv(i);
            let victim = p.captured(mv);
            let mut s = SEE_VAL[victim] * w.mvv
                + h.cap[pidx(p.board[mv.from()])][mv.to()][victim] as i32;
            if mv.is_promo() {
                s += if mv.promo_type() == QUEEN { 20000 } else { -30000 };
            }
            self.rate(i, s);
        }
        self.close();
    }

    /// Generates and scores the quiet moves.
    #[inline(never)]
    fn gen_quiets<const SET: usize>(&mut self, p: &Position, h: &Hist, c: &Ctx, ni: &NodeInfo, w: &Tuned<SET>) -> i32 {
        #[cfg(target_feature = "avx2")]
        if w.thr_ord == 0 && w.ord_new == 0 && (w.ord_low <= 0 || c.ply >= LOW) && (w.ord_threat * 3 / 2 + w.ord_check) as i64 <= fast::MOST_EXTRA {
            #[cfg(all(target_feature = "bmi2", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "avx512vbmi2", target_feature = "avx512bitalg"))]
            return self.gen_quiets_fast(p, h, c, ni, w);
            #[cfg(not(all(target_feature = "bmi2", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "avx512vbmi2", target_feature = "avx512bitalg")))]
            {
                self.gen_quiets_fast(p, h, c, ni, w);
                return NOT_KNOWN;
            }
        }
        self.gen_quiets_plain(p, h, c, ni, w);
        NOT_KNOWN
    }

    #[inline(always)]
    fn gen_quiets_plain<const SET: usize>(&mut self, p: &Position, h: &Hist, c: &Ctx, ni: &NodeInfo, w: &Tuned<SET>) {
        let start = self.append::<false, true>(p);
        self.cur = start;
        let stm = p.stm as usize;
        let main = &h.main[stm];
        let (h1, h2, h4, h6) = (&h.cont[c.c1], &h.cont[c.c2], &h.cont[c.c4], &h.cont[c.c6]);
        let hp = &h.pawn[c.pawn];
        // What each piece type must fear: attacks by cheaper pieces.
        let fear = [0, ni.by_pawn, ni.by_pawn, ni.by_minor, ni.by_rook, 0];
        let prey = if w.thr_ord != 0 { *self.prey.get_or_insert_with(|| p.prey(ni)) } else { [0; 6] };
        for i in start..self.n {
            let mv = self.mv(i);
            let (f, to) = (mv.from(), mv.to());
            let pc = p.board[f];
            let pt = (pc & 7) as usize;
            let ix = pidx(pc) * 64 + to;
            let mut s = main[has(ni.threats, f) as usize][has(ni.threats, to) as usize][mv.from_to()] as i32
                * w.ord_main
                + h1[ix] as i32 * w.ord_c1
                + h2[ix] as i32 * w.ord_c2
                + h4[ix] as i32 * w.ord_c4
                + hp[ix] as i32 * w.ord_pawn;
            if w.ord_c6 != 0 {
                s += h6[ix] as i32 * w.ord_c6;
            }
            if c.ply < LOW && w.ord_low > 0 {
                s += h.low[c.ply][mv.from_to()] as i32 * w.ord_low / (1 + c.ply as i32);
            }
            s /= 64;
            let danger = fear[pt];
            let scale = [0, 1, 1, 2, 3, 0][pt];
            s += (has(danger, f) as i32 - has(danger, to) as i32) * w.ord_threat * scale / 2;
            if has(ni.chk[pt], to) && !has(ni.by_minor, to) {
                s += w.ord_check;
            }
            if has(prey[pt] & !danger, to) && !has(prey[pt], f) {
                s += w.thr_ord;
            }
            if w.ord_new != 0 {
                s -= ((h1[ix] == 0) as i32 + (h2[ix] == 0) as i32 + (hp[ix] == 0) as i32) * w.ord_new;
            }
            self.rate(i, s);
        }
        self.close();
    }

    // As `Position::make`.
    #[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f")), inline(never))]
    pub fn next<const SET: usize>(&mut self, p: &Position, h: &Hist, c: &Ctx, ni: &NodeInfo, w: &Tuned<SET>) -> Move {
        // The best score of a list that has been written in this call.
        let mut known = NOT_KNOWN;
        loop {
            match self.stage {
                Stage::Tt => {
                    self.stage = Stage::GenNoisy;
                    return self.tt;
                }
                Stage::GenNoisy => {
                    known = self.gen_noisy(p, h, c, ni, w);
                    self.stage = Stage::Noisy;
                }
                Stage::Noisy => {
                    if self.cur < self.n {
                        let (mv, s) = self.best(known);
                        known = NOT_KNOWN;
                        let need = match self.mode {
                            Mode::Main => -s / w.good_cap,
                            Mode::ProbCut => self.see,
                            Mode::Noisy => return mv,
                        };
                        if p.see_ge_at(mv, need, ni) {
                            return mv;
                        }
                        if self.mode == Mode::Main {
                            // Remember losing captures at the front of the list.
                            self.m[self.bad].write(mv);
                            self.bad += 1;
                        }
                        continue;
                    }
                    self.stage = if self.mode == Mode::Main { Stage::Killer } else { Stage::Done };
                }
                Stage::Killer => {
                    self.stage = Stage::GenQuiet;
                    if !self.skip_quiets && self.killer.is_some() && !self.killer.is_noisy() && p.is_legal(self.killer) {
                        return self.killer;
                    }
                    self.killer = Move::NONE;
                }
                Stage::GenQuiet => {
                    if self.skip_quiets {
                        self.stage = Stage::Bad;
                        continue;
                    }
                    known = self.gen_quiets(p, h, c, ni, w);
                    self.stage = Stage::Quiet;
                }
                Stage::Quiet => {
                    if !self.skip_quiets && self.cur < self.n {
                        return self.best(known).0;
                    }
                    self.stage = Stage::Bad;
                }
                Stage::Bad => {
                    if self.bad_cur < self.bad {
                        self.bad_cur += 1;
                        return self.mv(self.bad_cur - 1);
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return Move::NONE,
            }
        }
    }

    /// Does the quiet move `mv` make a real threat: attack something worth more, or undefended,
    /// from a square that nothing cheaper attacks?
    #[inline(always)]
    pub fn threat(&mut self, p: &Position, ni: &NodeInfo, mv: Move) -> bool {
        let pt = (p.board[mv.from()] & 7) as usize;
        let prey = self.prey.get_or_insert_with(|| p.prey(ni))[pt];
        let danger = [0, ni.by_pawn, ni.by_pawn, ni.by_minor, ni.by_rook, 0][pt];
        has(prey & !danger, mv.to()) && !has(prey, mv.from())
    }

    pub fn in_bad_captures(&self) -> bool {
        self.stage == Stage::Bad
    }
}

/// Quiet moves in 512-bit registers, captures as columns of bytes.
#[cfg(all(
    target_feature = "bmi2",
    target_feature = "avx512bw",
    target_feature = "avx512vbmi",
    target_feature = "avx512vbmi2",
    target_feature = "avx512bitalg"
))]
mod fast {
    use super::*;
    use crate::position::Origin;
    use core::arch::x86_64::*;

    /// What a move can get at most for danger and checks: here nothing limits it.
    pub const MOST_EXTRA: i64 = i64::MAX;

    #[repr(C, align(64))]
    struct List<T, const N: usize>([MaybeUninit<T>; N]);
    impl<T, const N: usize> List<T, N> {
        #[inline(always)]
        fn new() -> Self {
            List([const { MaybeUninit::uninit() }; N])
        }
        #[inline(always)]
        fn start(&mut self) -> *mut T {
            self.0.as_mut_ptr() as *mut T
        }
    }

    #[repr(C, align(64))]
    struct Table([u8; 64]);
    static SQUARES: Table = {
        let mut t = [0; 64];
        let mut i = 0;
        while i < 64 {
            t[i] = i as u8;
            i += 1;
        }
        Table(t)
    };

    /// x with `bits` added to the 16-bit numbers named by `which`; they are not set yet.
    #[inline(always)]
    fn mark(x: __m512i, which: u64, bits: u16) -> __m512i {
        // SAFETY: AVX-512 is there, see the head of the module.
        unsafe { _mm512_mask_add_epi16(x, which as u32, x, _mm512_set1_epi16(bits as i16)) }
    }

    impl Picker {
        /// The moves of `gen_noisy_plain`, in the same order and with the same scores, and the best one of them. A list of origins and one of
        /// targets as below: most men can take nobody, and here that costs neither a loop nor a wrong guess. None, and nothing is
        /// written, where a promotion or en passant is possible.
        #[inline(always)]
        pub(super) fn gen_noisy_fast<const SET: usize>(&mut self, p: &Position, h: &Hist, ni: &NodeInfo, w: &Tuned<SET>) -> Option<i32> {
            const MOST: usize = 192;
            let (mut from, mut to) = (List::<u8, MOST>::new(), List::<u8, MOST>::new());
            let (from, to) = (from.start(), to.start());
            let mut n = 0;
            // SAFETY: 16 bytes are written at a time into lists with room for 192, and sixteen men have at most eight captures each. (In a game there are at most
            // 74 in all, on a board that `from_fen` takes at least 82.)
            let all = p.capture_targets(ni.threats, |origin, targets| unsafe {
                let squares = _mm512_load_si512(SQUARES.0.as_ptr() as *const _);
                let list = _mm512_castsi512_si128(_mm512_maskz_compress_epi8(targets, squares));
                let origins = match origin {
                    Origin::Square(s) => _mm_set1_epi8(s as i8),
                    Origin::Back(d) => _mm_add_epi8(list, _mm_set1_epi8(d)),
                };
                _mm_storeu_si128(to.add(n) as *mut _, list);
                _mm_storeu_si128(from.add(n) as *mut _, origins);
                n += targets.count_ones() as usize;
            });
            if !all {
                return None;
            }
            debug_assert!(self.n == 0);
            let (mut best, mut kept) = (NOT_KNOWN, 0);
            for i in 0..n {
                // SAFETY: the first n of both lists have been written, all of them squares; kept <= i.
                unsafe {
                    let (f, t) = (*from.add(i) as usize & 63, *to.add(i) as usize & 63);
                    let mv = Move::new(f, t, flag::CAPTURE);
                    let victim = (p.board[t] & 7) as usize;
                    let score = SEE_VAL[victim] * w.mvv + *h.cap.get_unchecked(pidx(p.board[f])).get_unchecked(t).get_unchecked(victim) as i32;
                    // As `rate` does it. The hash move has had its turn: the next one takes its place.
                    let score = score * 256 + 255 - kept as i32;
                    self.m.get_unchecked_mut(kept).write(mv);
                    self.s.get_unchecked_mut(kept).write(score);
                    let new = mv != self.tt;
                    best = best.max(if new { score } else { NOT_KNOWN });
                    kept += new as usize;
                }
            }
            self.n = kept;
            Some(best)
        }

        /// The moves of `gen_quiets_plain`, in the same order and with the same scores. One
        /// instruction turns a set of squares into a list of their numbers (byte compression, a
        /// publicly known way to list moves, used in facts.rs as well). So the moves are a list
        /// of origins and a list of targets, and all that depends on bits of squares is found
        /// for 64 moves at a time. Only the history tables are read move by move.
        ///
        /// Knows neither threats of our own (`thr_ord`) nor the table for the first plies.
        #[inline(always)]
        pub(super) fn gen_quiets_fast<const SET: usize>(&mut self, p: &Position, h: &Hist, c: &Ctx, ni: &NodeInfo, w: &Tuned<SET>) -> i32 {
            self.cur = self.n;
            let (mut from, mut to) = (List::<u8, ROOM>::new(), List::<u8, ROOM>::new());
            let (from, to) = (from.start(), to.start());
            let mut n = 0;
            // For each kind of move but the ordinary ones: which part of the lists it is.
            let mut parts = [(0, 0); 4];
            // SAFETY: a position has at most 218 moves; 16 are written at a time here, and 64
            // further down, into lists with room for 320.
            p.quiet_targets(ni.threats, |kind, origin, targets| unsafe {
                // Never more than 14 targets: a queen comes as a bishop and as a rook.
                let squares = _mm512_load_si512(SQUARES.0.as_ptr() as *const _);
                let list = _mm512_castsi512_si128(_mm512_maskz_compress_epi8(targets, squares));
                let origins = match origin {
                    Origin::Square(s) => _mm_set1_epi8(s as i8),
                    Origin::Back(d) => _mm_add_epi8(list, _mm_set1_epi8(d)),
                };
                _mm_storeu_si128(to.add(n) as *mut _, list);
                _mm_storeu_si128(from.add(n) as *mut _, origins);
                let count = targets.count_ones() as usize;
                if kind != flag::QUIET {
                    parts[kind as usize] = (n, count);
                }
                n += count;
            });
            let mut at = 0;
            let mut best = NOT_KNOWN;
            while at < n {
                // SAFETY: as above.
                let (f, t) = unsafe { (_mm512_loadu_si512(from.add(at) as *const _), _mm512_loadu_si512(to.add(at) as *const _)) };
                let there = if n - at >= 64 { !0 } else { (1 << (n - at)) - 1 };
                let marks = parts.map(|(first, count)| match first as i32 - at as i32 {
                    d @ -63..=63 => ((1u128 << count) - 1 << (64 + d) >> 64) as u64,
                    _ => 0,
                });
                best = best.max(self.score_quiets(p, h, c, ni, w, f, t, there, marks));
                at += 64;
            }
            best
        }

        /// Appends the moves from f to t for the bits of `there`, up to 64, with their scores, and returns the best one.
        /// `marks`: which of them are double steps and castling moves, by `flag`.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn score_quiets<const SET: usize>(&mut self, p: &Position, h: &Hist, c: &Ctx, ni: &NodeInfo, w: &Tuned<SET>, f: __m512i, t: __m512i, there: u64, marks: [u64; 4]) -> i32 {
            // SAFETY: AVX-512 is there. At most 64 moves are written behind the first n, all in
            // whole registers, so the lists need room for 64 more than there are moves. Squares are
            // below 64 and kinds of men below 6, so all numbers of table entries are inside them.
            unsafe {
                // The hash move and the killer have had their turn.
                let same = |m: Move| {
                    let k = _mm512_cmpeq_epi8_mask(f, _mm512_set1_epi8(m.from() as i8));
                    _mm512_mask_cmpeq_epi8_mask(k, t, _mm512_set1_epi8(m.to() as i8))
                };
                let left = there & !same(self.tt) & !same(self.killer);
                let marks = marks.map(|k| _pext_u64(k, left));
                let (f, t) = (_mm512_maskz_compress_epi8(left, f), _mm512_maskz_compress_epi8(left, t));
                let count = left.count_ones() as usize;

                let kind = _mm512_permutexvar_epi8(f, _mm512_loadu_si512(p.board.as_ptr() as *const _));
                let kind = _mm512_and_si512(kind, _mm512_set1_epi8(7));
                let [pawn, knight, bishop, rook, queen] = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN].map(|x| _mm512_cmpeq_epi8_mask(kind, _mm512_set1_epi8(x as i8)));
                // Which of these squares belong to a set?
                let among = |squares, set: Bb| _mm512_bitshuffle_epi64_mask(_mm512_set1_epi64(set as i64), squares);
                // What each kind of man must fear: attacks by cheaper ones.
                let fear = |x| among(x, ni.by_pawn) & (knight | bishop) | among(x, ni.by_minor) & rook | among(x, ni.by_rook) & queen;
                let (fear_from, fear_to) = (fear(f), fear(t));
                let check = |x: usize| among(t, ni.chk[x] & !ni.by_minor);
                let checks = check(PAWN) & pawn | check(KNIGHT) & knight | check(BISHOP) & bishop | check(ROOK) & rook | check(QUEEN) & queen;
                let (hit_from, hit_to) = (among(f, ni.threats), among(t, ni.threats));

                // The moves, and the numbers of their entries in the tables.
                let (mut man_to, mut from_to) = (List::<u16, 64>::new(), List::<u16, 64>::new());
                let (man_to, from_to) = (man_to.start(), from_to.start());
                let moves = (self.m.as_mut_ptr() as *mut u16).add(self.n);
                for i in (0..count).step_by(32) {
                    let wide = |x| _mm512_cvtepu8_epi16(if i == 0 { _mm512_castsi512_si256(x) } else { _mm512_extracti64x4_epi64::<1>(x) });
                    let (f, t, kind) = (wide(f), wide(t), wide(kind));
                    _mm512_store_si512(man_to.add(i) as *mut _, _mm512_or_si512(_mm512_slli_epi16::<6>(kind), t));
                    // [origin attacked][target attacked][from-to]
                    let x = _mm512_or_si512(_mm512_slli_epi16::<6>(f), t);
                    let x = mark(mark(x, hit_from >> i, 2 << 12), hit_to >> i, 1 << 12);
                    _mm512_store_si512(from_to.add(i) as *mut _, x);
                    let mut m = _mm512_or_si512(f, _mm512_slli_epi16::<6>(t));
                    for x in [flag::DOUBLE, flag::CASTLE_K, flag::CASTLE_Q] {
                        m = mark(m, marks[x as usize] >> i, x << 12);
                    }
                    _mm512_storeu_si512(moves.add(i) as *mut _, m);
                }

                let own = p.stm as usize * 384;
                let main = h.main[p.stm as usize].as_ptr() as *const i16;
                let row = |r: &[i16; 768]| r.as_ptr().add(own);
                let (h1, h2, h4, h6) = (row(&h.cont[c.c1]), row(&h.cont[c.c2]), row(&h.cont[c.c4]), row(&h.cont[c.c6]));
                let hp = row(&h.pawn[c.pawn]);
                let mut sums = List::<i32, 64>::new();
                let sums = sums.start();
                for i in 0..count {
                    let (a, b) = (*from_to.add(i) as usize, *man_to.add(i) as usize);
                    let mut s = *main.add(a) as i32 * w.ord_main
                        + *h1.add(b) as i32 * w.ord_c1
                        + *h2.add(b) as i32 * w.ord_c2
                        + *h4.add(b) as i32 * w.ord_c4
                        + *hp.add(b) as i32 * w.ord_pawn;
                    if w.ord_c6 != 0 {
                        s += *h6.add(b) as i32 * w.ord_c6;
                    }
                    *sums.add(i) = s;
                }

                let price = [0, 1, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0].map(|x| w.ord_threat * x / 2);
                let price = _mm512_loadu_si512(price.as_ptr() as *const _);
                let scores = (self.s.as_mut_ptr() as *mut i32).add(self.n);
                const DOWN: [i32; 16] = [0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15];
                let mut best = _mm512_set1_epi32(NOT_KNOWN);
                for i in (0..count).step_by(16) {
                    // / 64, rounded towards zero
                    let s = _mm512_load_si512(sums.add(i) as *const _);
                    let s = _mm512_srai_epi32::<6>(_mm512_add_epi32(s, _mm512_srli_epi32::<26>(_mm512_srai_epi32::<31>(s))));
                    let kind = match i {
                        0 => _mm512_castsi512_si128(kind),
                        16 => _mm512_extracti32x4_epi32::<1>(kind),
                        32 => _mm512_extracti32x4_epi32::<2>(kind),
                        _ => _mm512_extracti32x4_epi32::<3>(kind),
                    };
                    let price = _mm512_permutexvar_epi32(_mm512_cvtepu8_epi32(kind), price);
                    let s = _mm512_mask_add_epi32(s, (fear_from >> i) as u16, s, price);
                    let s = _mm512_mask_sub_epi32(s, (fear_to >> i) as u16, s, price);
                    let s = _mm512_mask_add_epi32(s, (checks >> i) as u16, s, _mm512_set1_epi32(w.ord_check));
                    // As `rate` does it.
                    let index = _mm512_add_epi32(_mm512_set1_epi32(255 - (self.n + i) as i32), _mm512_loadu_si512(DOWN.as_ptr() as *const _));
                    let s = _mm512_add_epi32(_mm512_slli_epi32::<8>(s), index);
                    _mm512_storeu_si512(scores.add(i) as *mut _, s);
                    best = _mm512_mask_max_epi32(best, if count - i < 16 { (1 << (count - i)) - 1 } else { !0 }, best, s);
                }
                self.n += count;
                _mm512_reduce_max_epi32(best)
            }
        }
    }
}

/// Quiet moves in 256-bit registers.
#[cfg(all(
    target_feature = "avx2",
    not(all(
        target_feature = "bmi2",
        target_feature = "avx512bw",
        target_feature = "avx512vbmi",
        target_feature = "avx512vbmi2",
        target_feature = "avx512bitalg"
    ))
))]
mod fast {
    use super::*;
    use crate::position::Origin;
    use core::arch::x86_64::*;

    /// What a move can get at most for danger and checks: a number of 16 bits here.
    pub const MOST_EXTRA: i64 = i16::MAX as i64;

    #[repr(C, align(32))]
    struct List<T, const N: usize>([MaybeUninit<T>; N]);
    impl<T, const N: usize> List<T, N> {
        #[inline(always)]
        fn new() -> Self {
            List([const { MaybeUninit::uninit() }; N])
        }
        #[inline(always)]
        fn start(&mut self) -> *mut T {
            self.0.as_mut_ptr() as *mut T
        }
    }

    /// A table by kind of man in all quarters of a register: pieces of both colours find their number in it (`look`).
    #[inline(always)]
    fn by_kind(t: [u8; 8]) -> __m256i {
        // SAFETY: AVX2 is there, see the head of the module.
        unsafe { _mm256_set1_epi64x(i64::from_le_bytes(t)) }
    }
    /// Two sets share a table of 16 bytes, one byte for each rank. This is added to the rank to find it in the first
    /// or in the second set, or to get 0.
    const FIRST: u8 = 0;
    const SECOND: u8 = 8;
    const NONE: u8 = 0x80;

    impl Picker {
        /// The moves of `gen_quiets_plain`, in the same order and with the same scores. The moves are written down as lists
        /// of origins, targets and kinds of men; what depends on bits of squares is then found for 32 moves at a time.
        /// Only the history tables are read move by move.
        ///
        /// Knows neither threats of our own (`thr_ord`) nor the table for the first plies.
        #[inline(always)]
        pub(super) fn gen_quiets_fast<const SET: usize>(&mut self, p: &Position, h: &Hist, c: &Ctx, ni: &NodeInfo, w: &Tuned<SET>) {
            // Room for the 218 moves that a position can have, and for whole registers behind them.
            let (mut from, mut to, mut kind) = (List::<u8, ROOM>::new(), List::<u8, ROOM>::new(), List::<u8, ROOM>::new());
            let (from, to, kind) = (from.start(), to.start(), kind.start());
            let mut n = 0;
            // SAFETY: AVX2 is there; the lists have room (never more than 14 targets at once: a queen comes as a bishop and
            // as a rook). Squares are below 64 and kinds of men below 6, so all numbers of table entries are inside them.
            unsafe {
                p.quiet_targets(ni.threats, |flag, origin, targets| {
                    let mut b = targets;
                    // The piece on the origin; bits 4 and 5 hold the kind of move.
                    let man = match origin {
                        Origin::Square(s) => p.board[s],
                        Origin::Back(_) => PAWN as u8,
                    };
                    _mm_storeu_si128(kind.add(n) as *mut _, _mm_set1_epi8((man | (flag as u8) << 4) as i8));
                    match origin {
                        Origin::Square(s) => {
                            _mm_storeu_si128(from.add(n) as *mut _, _mm_set1_epi8(s as i8));
                            while b != 0 {
                                *to.add(n) = pop(&mut b) as u8;
                                n += 1;
                            }
                        }
                        Origin::Back(d) => {
                            while b != 0 {
                                let t = pop(&mut b) as u8;
                                *to.add(n) = t;
                                *from.add(n) = t.wrapping_add_signed(d);
                                n += 1;
                            }
                        }
                    }
                });
                // One list in a thousand is longer; the rest of this function has room for 64 moves.
                if n > 64 {
                    return self.gen_quiets_plain(p, h, c, ni, w);
                }
                self.cur = self.n;

                // The hash move and the killer have had their turn: the lists close over them.
                for m in [self.tt, self.killer] {
                    let (f, t) = (_mm256_set1_epi8(m.from() as i8), _mm256_set1_epi8(m.to() as i8));
                    let load = |x: *const u8, i: usize| _mm256_loadu_si256(x.add(i) as *const _);
                    let same = |i: usize| _mm256_movemask_epi8(_mm256_and_si256(_mm256_cmpeq_epi8(load(from, i), f), _mm256_cmpeq_epi8(load(to, i), t))) as u32;
                    // Its place, or n if it is not there; then nothing happens to the lists.
                    let at = (((same(32) as u64) << 32 | same(0) as u64).trailing_zeros() as usize).min(n);
                    for x in [from, to, kind] {
                        let (a, b) = (load(x, at + 1), load(x, at + 33));
                        _mm256_storeu_si256(x.add(at) as *mut _, a);
                        _mm256_storeu_si256(x.add(at + 32) as *mut _, b);
                    }
                    n -= (at < n) as usize;
                }

                let (mut man_to, mut from_to, mut extra) = (List::<u16, 64>::new(), List::<u16, 64>::new(), List::<i16, 64>::new());
                let (man_to, from_to, extra) = (man_to.start(), from_to.start(), extra.start());
                let moves = (self.m.as_mut_ptr() as *mut u16).add(self.n);
                for i in (0..n).step_by(32) {
                    let (and, or) = (|a, b| _mm256_and_si256(a, b), |a, b| _mm256_or_si256(a, b));
                    let look = |table, x| _mm256_shuffle_epi8(table, x);
                    let all = |x: u8| _mm256_set1_epi8(x as i8);
                    // The middle quarters are swapped, so that interleaving two registers gives the numbers of the
                    // first 16 moves and those of the last 16.
                    let load = |x: *const u8| _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_loadu_si256(x.add(i) as *const _));
                    let (f, t, kind) = (load(from), load(to), load(kind));
                    let zip = |a, b| [_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b)];
                    // a + 64 * b
                    let join = |a, b| zip(a, b).map(|x| _mm256_maddubs_epi16(x, _mm256_set1_epi16(64 << 8 | 1)));

                    // Does a square belong to a set? Its rank says which byte of the set, its file which bit. Two sets share
                    // a table, and the kind of man chooses between them.
                    let two = |a: Bb, b: Bb| _mm256_broadcastsi128_si256(_mm_set_epi64x(b as i64, a as i64));
                    let rank = |x| and(_mm256_srli_epi16::<3>(x), all(7));
                    let file = |x| look(_mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64), x);
                    let has = |bytes, file| _mm256_cmpeq_epi8(and(bytes, file), file);
                    let ((f_rank, f_file), (t_rank, t_file)) = ((rank(f), file(f)), (rank(t), file(t)));
                    let quiet = !ni.by_minor;
                    let [cheap, last] = [two(ni.by_pawn, ni.by_minor), two(ni.by_rook, ni.chk[QUEEN] & quiet)];
                    let (light, heavy) = (two(ni.chk[PAWN] & quiet, ni.chk[KNIGHT] & quiet), two(ni.chk[BISHOP] & quiet, ni.chk[ROOK] & quiet));
                    // What each kind of man must fear: attacks by cheaper ones.
                    let (a, b) = (look(by_kind([NONE, FIRST, FIRST, SECOND, NONE, NONE, NONE, NONE]), kind), look(by_kind([NONE, NONE, NONE, NONE, FIRST, NONE, NONE, NONE]), kind));
                    let fear = |rank, file| has(or(look(cheap, or(rank, a)), look(last, or(rank, b))), file);
                    let (fear_from, fear_to) = (fear(f_rank, f_file), fear(t_rank, t_file));
                    let from_table = |table, of: [u8; 8]| look(table, or(t_rank, look(by_kind(of), kind)));
                    let checks = or(
                        or(from_table(light, [FIRST, SECOND, NONE, NONE, NONE, NONE, NONE, NONE]), from_table(heavy, [NONE, NONE, FIRST, SECOND, NONE, NONE, NONE, NONE])),
                        from_table(last, [NONE, NONE, NONE, NONE, SECOND, NONE, NONE, NONE]),
                    );
                    let checks = has(checks, t_file);
                    let threats = _mm256_set1_epi64x(ni.threats as i64);
                    let (hit_from, hit_to) = (has(look(threats, f_rank), f_file), has(look(threats, t_rank), t_file));

                    // The moves, and the numbers of their entries in the tables.
                    let codes = join(f, t);
                    let flags = zip(_mm256_setzero_si256(), and(kind, all(0x30)));
                    // [origin attacked][target attacked][from-to]
                    let entries = join(t, or(f, or(and(hit_from, all(0x80)), and(hit_to, all(0x40)))));
                    let men = join(t, and(kind, all(7)));
                    // What is added for danger and checks: 1 for a man that leaves danger, -1 for one that walks into it,
                    // times the price of his kind.
                    let price = [0, 1, 1, 2, 3, 0, 0, 0].map(|x| w.ord_threat * x / 2);
                    let price = zip(look(by_kind(price.map(|x| x as u8)), kind), look(by_kind(price.map(|x| (x >> 8) as u8)), kind));
                    let sign = _mm256_sub_epi8(fear_to, fear_from);
                    let (sign, checks) = (zip(sign, sign), zip(checks, checks));
                    for k in 0..2 {
                        let at = i + 16 * k;
                        _mm256_storeu_si256(moves.add(at) as *mut _, or(codes[k], flags[k]));
                        _mm256_store_si256(from_to.add(at) as *mut _, entries[k]);
                        _mm256_store_si256(man_to.add(at) as *mut _, men[k]);
                        let x = _mm256_add_epi16(_mm256_sign_epi16(price[k], sign[k]), and(checks[k], _mm256_set1_epi16(w.ord_check as i16)));
                        _mm256_store_si256(extra.add(at) as *mut _, x);
                    }
                }

                let own = p.stm as usize * 384;
                let main = h.main[p.stm as usize].as_ptr() as *const i16;
                let row = |r: &[i16; 768]| r.as_ptr().add(own);
                let (h1, h2, h4, h6) = (row(&h.cont[c.c1]), row(&h.cont[c.c2]), row(&h.cont[c.c4]), row(&h.cont[c.c6]));
                let hp = row(&h.pawn[c.pawn]);
                let mut sums = List::<i32, 64>::new();
                let sums = sums.start();
                for i in 0..n {
                    let (a, b) = (*from_to.add(i) as usize, *man_to.add(i) as usize);
                    let mut s = *main.add(a) as i32 * w.ord_main
                        + *h1.add(b) as i32 * w.ord_c1
                        + *h2.add(b) as i32 * w.ord_c2
                        + *h4.add(b) as i32 * w.ord_c4
                        + *hp.add(b) as i32 * w.ord_pawn;
                    if w.ord_c6 != 0 {
                        s += *h6.add(b) as i32 * w.ord_c6;
                    }
                    *sums.add(i) = s;
                }

                let scores = (self.s.as_mut_ptr() as *mut i32).add(self.n);
                let mut index = _mm256_sub_epi32(_mm256_set1_epi32(255 - self.n as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                for i in (0..n).step_by(8) {
                    // / 64, rounded towards zero
                    let s = _mm256_load_si256(sums.add(i) as *const _);
                    let s = _mm256_srai_epi32::<6>(_mm256_add_epi32(s, _mm256_srli_epi32::<26>(_mm256_srai_epi32::<31>(s))));
                    let s = _mm256_add_epi32(s, _mm256_cvtepi16_epi32(_mm_load_si128(extra.add(i) as *const _)));
                    // As `rate` does it.
                    _mm256_storeu_si256(scores.add(i) as *mut _, _mm256_add_epi32(_mm256_slli_epi32::<8>(s), index));
                    index = _mm256_sub_epi32(index, _mm256_set1_epi32(8));
                }
                self.n += n;
                self.close();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `best` gives the moves by their scores and the first of several equal ones first, whatever stands behind the list.
    #[test]
    fn best_comes_first() {
        let mut rng = Rng(5);
        for _ in 0..5_000 {
            let mut k = Picker::new(Mode::Main, Move::NONE, Move::NONE, 0);
            for x in &mut k.s {
                x.write(i32::MAX);
            }
            k.n = 1 + rng.below(218);
            let kinds = [2, 20, 1_000_000][rng.below(3)];
            let mut list: Vec<(Move, i32)> = (0..k.n).map(|i| (Move(i as u16 + 1), rng.below(kinds) as i32 - kinds as i32 / 2)).collect();
            for (i, x) in list.iter().enumerate() {
                k.m[i].write(x.0);
                k.rate(i, x.1);
            }
            k.close();
            for i in 0..k.n {
                let b = (i..k.n).fold(i, |b, j| if list[j].1 > list[b].1 { j } else { b });
                list.swap(i, b);
                assert_eq!(k.best(NOT_KNOWN), list[i], "move {i} of {}", k.n);
            }
        }
    }

    /// `gen_quiets` itself, with all weights that the tuning may try: those that the fast form does not know, or that are too large for
    /// it, must go to the plain one.
    #[test]
    fn quiets_match_for_all_parameters() {
        crate::init();
        let mut rng = Rng(78);
        let mut h: Box<Hist> = crate::util::zeroed_box();
        let tables = [h.cont.as_flattened_mut(), h.pawn.as_flattened_mut(), h.low.as_flattened_mut(), h.main.as_flattened_mut().as_flattened_mut().as_flattened_mut()];
        for e in tables.into_iter().flatten() {
            *e = (rng.below(2 * HMAX as usize + 1) as i32 - HMAX) as i16;
        }
        let mut w = Tuned::<0>::default();
        let mut large = 0;
        for f in crate::bench::FENS {
            for _ in 0..100 {
                for (name, start, least, most) in crate::params::INFO.iter().filter(|x| x.0.starts_with("ord_") || x.0 == "thr_ord") {
                    // The ends of the range as often as the usual value and as anything between.
                    w.set(name, [*least, *most, *start, least + rng.below((most - least + 1) as usize) as i32][rng.below(4)]);
                }
                let mut p = Position::from_fen(f).unwrap();
                for _ in 0..30 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    let mut row = || rng.below(NO_PC + 1);
                    let c = Ctx { c1: row(), c2: row(), c4: row(), c6: row(), pawn: pawn_ix(&p), ply: rng.below(2 * LOW) };
                    let ni = p.node_info();
                    let mut both = [0, 1].map(|_| Picker::new(Mode::Main, Move::NONE, Move::NONE, 0));
                    both[0].gen_quiets_plain(&p, &h, &c, &ni, &w);
                    both[1].gen_quiets(&p, &h, &c, &ni, &w);
                    let [a, b] = &both;
                    assert_eq!(a.n, b.n, "{}", p.fen());
                    for i in 0..a.n {
                        // SAFETY: both have written these entries.
                        let [x, y] = [a, b].map(|x| unsafe { (x.m[i].assume_init(), x.s[i].assume_init()) });
                        assert_eq!(x, y, "{} move {i} {} with {:?}", p.fen(), x.0.uci(), *w);
                    }
                    large += (w.ord_threat * 3 / 2 + w.ord_check > i16::MAX as i32) as usize;
                    p.make(l.as_slice()[rng.below(l.n)]);
                }
            }
        }
        assert!(large > 1000, "{large}");
    }

    /// Captures: the same moves as `gen_noisy_plain`, in the same order, with the same scores, and the best one known in advance.
    #[cfg(all(target_feature = "bmi2", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "avx512vbmi2", target_feature = "avx512bitalg"))]
    #[test]
    fn fast_captures_match() {
        crate::init();
        let mut rng = Rng(79);
        let mut h: Box<Hist> = crate::util::zeroed_box();
        for e in h.cap.as_flattened_mut().as_flattened_mut() {
            *e = (rng.below(2 * HMAX as usize + 1) as i32 - HMAX) as i16;
        }
        let (mut seen, mut most, mut plain, mut checks, mut pins) = (0, 0, 0, 0, 0);
        let mut w = Tuned::<0>::default();
        let many = ["1k6/1r1q1r2/2n1b1n1/1P1P1P2/1p1p1p2/2N1B1N1/1R1Q1R2/1K6 w - - 0 1", "r3k2r/8/8/3q4/8/q6q/8/4K3 b kq - 0 1", "1k1n1Q2/1n1Q1n1Q/1Q1n1Q1n/1n1Q1n1Q/1Q1n1Q1n/1n1Q1n1Q/KQ1n1Q1n/1n1Q1n1Q w - - 0 1"];
        for f in crate::bench::FENS.into_iter().chain(many) {
            for game in 0..200 {
                w.set("mvv", [24, 4, 96, 4 + game % 93][game as usize % 4]);
                let mut p = Position::from_fen(f).unwrap();
                for _ in 0..80 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    let tt = if rng.below(3) == 0 { Move::NONE } else { l.as_slice()[rng.below(l.n)] };
                    let ni = p.node_info();
                    let mut both = [0, 1].map(|_| Picker::new(Mode::Noisy, tt, Move::NONE, 0));
                    both[0].gen_noisy_plain(&p, &h, &w);
                    match both[1].gen_noisy_fast(&p, &h, &ni, &w) {
                        None => plain += 1,
                        Some(best) => {
                            let [a, b] = &both;
                            assert_eq!(a.n, b.n, "{}", p.fen());
                            // SAFETY: both have written these entries.
                            let read = |x: &Picker| (0..x.n).map(|i| unsafe { (x.m[i].assume_init(), x.s[i].assume_init()) }).collect::<Vec<_>>();
                            assert_eq!(read(a), read(b), "{}", p.fen());
                            assert_eq!(best, read(a).iter().map(|x| x.1).max().unwrap_or(NOT_KNOWN), "{}", p.fen());
                            most = most.max(a.n);
                            seen += a.n;
                            checks += (p.in_check() && a.n > 0) as usize;
                            pins += (p.pinned != 0 && a.n > 0) as usize;
                        }
                    }
                    p.make(l.as_slice()[rng.below(l.n)]);
                }
            }
        }
        assert!(seen > 200_000 && most > 80 && plain > 1000 && checks > 1000 && pins > 1000, "{seen} {most} {plain} {checks} {pins}");
    }

    /// The same moves as `gen_quiets_plain`, in the same order, with the same scores.
    #[cfg(target_feature = "avx2")]
    #[test]
    fn fast_quiets_match() {
        crate::init();
        let mut rng = Rng(77);
        let mut h: Box<Hist> = crate::util::zeroed_box();
        let tables = [h.cont.as_flattened_mut(), h.pawn.as_flattened_mut(), h.main.as_flattened_mut().as_flattened_mut().as_flattened_mut()];
        for e in tables.into_iter().flatten() {
            *e = (rng.below(2 * HMAX as usize + 1) as i32 - HMAX) as i16;
        }
        let mut quick = Tuned::<0>::default();
        *quick = crate::params::quick();
        let (mut seen, mut most, mut castles, mut checks) = (0, 0, 0, 0);
        // Also some with very many moves, and castling at the end of them.
        let many = ["R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1", "4k3/8/Q6Q/8/3Q4/8/8/R3K2R w KQ - 0 1", "r3k2r/8/8/3q4/8/q6q/8/4K3 b kq - 0 1"];
        let mut late = 0;
        for f in crate::bench::FENS.into_iter().chain(many) {
            for game in 0..150 {
                let w = if game % 2 == 0 { &Tuned::default() } else { &quick };
                let mut p = Position::from_fen(f).unwrap();
                for _ in 0..80 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    let mut any = || if rng.below(3) == 0 { Move::NONE } else { l.as_slice()[rng.below(l.n)] };
                    let (tt, killer) = (any(), any());
                    let killer = if killer.is_noisy() { Move::NONE } else { killer };
                    let mut row = || rng.below(NO_PC + 1);
                    let c = Ctx { c1: row(), c2: row(), c4: row(), c6: row(), pawn: pawn_ix(&p), ply: LOW };
                    let ni = p.node_info();
                    let before = rng.below(9);
                    let mut both = [0, 1].map(|_| Picker { n: before, ..Picker::new(Mode::Main, tt, killer, 0) });
                    both[0].gen_quiets_plain(&p, &h, &c, &ni, w);
                    let _best = both[1].gen_quiets_fast(&p, &h, &c, &ni, w);
                    let [a, b] = &both;
                    #[cfg(all(target_feature = "bmi2", target_feature = "avx512bw", target_feature = "avx512vbmi", target_feature = "avx512vbmi2", target_feature = "avx512bitalg"))]
                    {
                        // SAFETY: as below.
                        let largest = (before..a.n).map(|i| unsafe { a.s[i].assume_init() }).max();
                        assert_eq!(_best, largest.unwrap_or(NOT_KNOWN), "{}", p.fen());
                    }
                    assert_eq!((a.n, a.cur), (b.n, b.cur), "{}", p.fen());
                    for i in before..a.n {
                        // SAFETY: both have written these entries.
                        let [x, y] = [a, b].map(|x| unsafe { (x.m[i].assume_init(), x.s[i].assume_init()) });
                        assert_eq!(x, y, "{} move {i} {}", p.fen(), x.0.uci());
                        castles += x.0.is_castle() as usize;
                        late += (x.0.is_castle() && i - before >= 64) as usize;
                    }
                    most = most.max(a.n - before);
                    checks += p.in_check() as usize;
                    seen += a.n - before;
                    p.make(l.as_slice()[rng.below(l.n)]);
                }
            }
        }
        assert!(seen > 1_000_000 && most > 150 && castles > 1000 && late > 100 && checks > 1000, "{seen} {most} {castles} {late} {checks}");
    }
}
