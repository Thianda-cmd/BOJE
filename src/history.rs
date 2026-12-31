//! Move ordering statistics and evaluation corrections, one set per thread. The
//! corrections are an idea of Caissa; how they learn follows Stockfish (it stands in
//! the Chess Programming Wiki too), and our set of tables is close to Reckless's.

use crate::position::Position;
use crate::types::*;

pub const HMAX: i32 = 16384;
/// Row used when there is no previous move.
pub const NO_PC: usize = 768;
/// Self-play searches are tiny and many run side by side: `BOJE_SMALL=1` at build
/// time shrinks the tables that would only overflow the shared cache (+5% speed).
const SMALL: bool = option_env!("BOJE_SMALL").is_some();
const PAWN_SETS: usize = if SMALL { 128 } else { 1024 };
/// Plies below the root with their own ordering table.
pub const LOW: usize = 5;
const CORR: usize = if SMALL { 4096 } else { 16384 };
const CMAX: i32 = 1024;

#[inline(always)]
pub fn grav(e: &mut i16, bonus: i32) {
    let b = bonus.clamp(-HMAX, HMAX);
    *e = (*e as i32 + b - *e as i32 * b.abs() / HMAX) as i16;
}

#[inline(always)]
fn cgrav(e: &mut i16, bonus: i32) {
    *e = (*e as i32 + bonus - *e as i32 * bonus.abs() / CMAX) as i16;
}

/// Aligned so that every row of `cont` and `pawn` starts a cache line.
#[repr(C, align(64))]
pub struct Hist {
    /// [side][origin attacked][target attacked][from-to]
    pub main: [[[[i16; 4096]; 2]; 2]; 2],
    /// [distance from the root][from-to], cleared before every search
    pub low: [[i16; 4096]; LOW],
    /// [piece][to][captured type]
    pub cap: [[[i16; 8]; 64]; 12],
    /// [earlier piece-to][piece-to]
    pub cont: [[i16; 768]; 769],
    /// [pawn structure][piece-to]
    pub pawn: [[i16; 768]; PAWN_SETS],
    /// Corrections by structure and side to move: for a structure both sides stand beside each other, so what a node has read is what the nodes
    /// after a move need, as long as the move leaves this structure alone.
    c_pawn: [[i16; 2]; CORR],
    /// [whose pieces][structure][side to move]
    c_np: [[[i16; 2]; CORR]; 2],
    c_minor: [[i16; 2]; CORR],
    c_major: [[i16; 2]; CORR],
    c_cont: [[i16; 768]; 769],
    // [side to move][key], see keys.rs
    c_pass: [[i16; 65536]; 2],
    c_shield: [[i16; 256]; 2],
    c_tens: [[i16; 256]; 2],
}

#[inline(always)]
pub fn pawn_ix(p: &Position) -> usize {
    p.pawn_key as usize & (PAWN_SETS - 1)
}

/// Dense piece-to index of a move.
#[inline(always)]
pub fn pc_to(p: &Position, mv: Move) -> usize {
    pidx(p.board[mv.from()]) * 64 + mv.to()
}

impl Hist {
    /// Weighted corrections in units of 1/512 centipawn. `m1`, `m2` are the
    /// piece-to indices of the last two moves.
    #[inline(always)]
    pub fn correction(&self, p: &Position, m1: usize, m2: usize, w: &[i32; 5]) -> i32 {
        let s = p.stm as usize;
        let ix = |k: u64| k as usize & (CORR - 1);
        self.c_pawn[ix(p.pawn_key)][s] as i32 * w[0]
            + (self.c_np[0][ix(p.np_key[0])][s] as i32 + self.c_np[1][ix(p.np_key[1])][s] as i32) * w[1]
            + self.c_minor[ix(p.minor_key)][s] as i32 * w[2]
            + self.c_major[ix(p.major_key)][s] as i32 * w[3]
            + if m1 < NO_PC { self.c_cont[m2][m1] as i32 * w[4] } else { 0 }
    }

    /// The corrections by passed pawns, the kings' pawns and hanging men, as `correction`.
    pub fn more_correction(&self, p: &Position, w: [i32; 3]) -> i32 {
        let s = p.stm as usize;
        let mut c = 0;
        if w[0] != 0 {
            c += self.c_pass[s][crate::keys::passed(p)] as i32 * w[0];
        }
        if w[1] != 0 {
            c += self.c_shield[s][crate::keys::shield(p)] as i32 * w[1];
        }
        if w[2] != 0 {
            c += self.c_tens[s][crate::keys::tension(p)] as i32 * w[2];
        }
        c
    }

    /// They learn like the others.
    pub fn update_more(&mut self, p: &Position, w: [i32; 3], b: i32) {
        let b = b.clamp(-CMAX / 4, CMAX / 4);
        let s = p.stm as usize;
        if w[0] != 0 {
            cgrav(&mut self.c_pass[s][crate::keys::passed(p)], b);
        }
        if w[1] != 0 {
            cgrav(&mut self.c_shield[s][crate::keys::shield(p)], b);
        }
        if w[2] != 0 {
            cgrav(&mut self.c_tens[s][crate::keys::tension(p)], b);
        }
    }

    pub fn forget_corrections(&mut self) {
        self.c_pass.iter_mut().for_each(|t| t.fill(0));
        self.c_shield.iter_mut().for_each(|t| t.fill(0));
        self.c_tens.iter_mut().for_each(|t| t.fill(0));
        self.c_pawn.as_flattened_mut().fill(0);
        self.c_np.as_flattened_mut().as_flattened_mut().fill(0);
        self.c_minor.as_flattened_mut().fill(0);
        self.c_major.as_flattened_mut().fill(0);
        self.c_cont.iter_mut().for_each(|t| t.fill(0));
    }

    /// Let the move statistics fade: each table loses the given share, in 1/64.
    pub fn fade(&mut self, main: i32, cont: i32, cap: i32, pawn: i32) {
        fn less(t: &mut [i16], f: i32) {
            for e in t {
                *e = (*e as i32 * (64 - f) / 64) as i16;
            }
        }
        if main > 0 {
            self.main.iter_mut().flatten().flatten().for_each(|t| less(t, main));
        }
        if cont > 0 {
            self.cont.iter_mut().for_each(|t| less(t, cont));
        }
        if cap > 0 {
            self.cap.iter_mut().flatten().for_each(|t| less(t, cap));
        }
        if pawn > 0 {
            self.pawn.iter_mut().for_each(|t| less(t, pawn));
        }
    }

    /// What an unknown move counts at the beginning of a game.
    pub fn begin(&mut self, cont: i32, pawn: i32, cap: i32) {
        if cont != 0 {
            self.cont.iter_mut().for_each(|t| t.fill(cont as i16));
        }
        if pawn != 0 {
            self.pawn.iter_mut().for_each(|t| t.fill(pawn as i16));
        }
        if cap != 0 {
            self.cap.iter_mut().flatten().for_each(|t| t.fill(cap as i16));
        }
    }

    /// Forget which moves were good: for searches in unrelated positions.
    pub fn forget_moves(&mut self) {
        self.main = [[[[0; 4096]; 2]; 2]; 2];
        self.cap = [[[0; 8]; 64]; 12];
        self.cont.iter_mut().for_each(|t| t.fill(0));
        self.pawn.iter_mut().for_each(|t| t.fill(0));
    }

    /// Ask for the correction entries of a position before they are needed. `m1`, `m2`
    /// are the last two moves as in `correction`.
    #[inline(always)]
    pub fn prefetch_correction(&self, p: &Position, m1: usize, m2: usize) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch reads nothing; all addresses lie inside the tables anyway.
        unsafe {
            use core::arch::x86_64::*;
            let get = |t: &[[i16; 2]; CORR], k: u64| {
                _mm_prefetch(t.as_ptr().add(k as usize & (CORR - 1)) as *const i8, _MM_HINT_T0);
            };
            get(&self.c_pawn, p.pawn_key);
            get(&self.c_np[0], p.np_key[0]);
            get(&self.c_np[1], p.np_key[1]);
            get(&self.c_minor, p.minor_key);
            get(&self.c_major, p.major_key);
            if m1 < NO_PC {
                _mm_prefetch(&self.c_cont[m2][m1] as *const i16 as *const i8, _MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (p, m1, m2);
    }

    /// Ask for what scoring the quiet moves of side `stm` will read: in each row of
    /// continuation and pawn history the half of that side's pieces, 768 bytes. The
    /// tables are too large to stay in the processor's own cache, and the rows are known
    /// long before the quiet moves are generated.
    #[inline(always)]
    pub fn prefetch_quiets(&self, stm: usize, c: &crate::picker::Ctx) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch reads nothing; all addresses lie inside the rows anyway.
        unsafe {
            use core::arch::x86_64::*;
            for row in [&self.cont[c.c1], &self.cont[c.c2], &self.cont[c.c4], &self.pawn[c.pawn]] {
                let half = (row.as_ptr() as *const i8).add(stm * 768);
                for line in (0..768).step_by(64) {
                    _mm_prefetch(half.add(line), _MM_HINT_T0);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (stm, c);
    }

    pub fn update_correction(&mut self, p: &Position, m1: usize, m2: usize, b: i32) {
        let b = b.clamp(-CMAX / 4, CMAX / 4);
        let s = p.stm as usize;
        let ix = |k: u64| k as usize & (CORR - 1);
        cgrav(&mut self.c_pawn[ix(p.pawn_key)][s], b);
        cgrav(&mut self.c_np[0][ix(p.np_key[0])][s], b);
        cgrav(&mut self.c_np[1][ix(p.np_key[1])][s], b);
        cgrav(&mut self.c_minor[ix(p.minor_key)][s], b);
        cgrav(&mut self.c_major[ix(p.major_key)][s], b);
        if m1 < NO_PC {
            cgrav(&mut self.c_cont[m2][m1], b);
        }
    }
}
