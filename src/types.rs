//! Basic types shared by the whole engine.

use std::mem::MaybeUninit;

pub type Bb = u64;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;

/// A piece is `colour << 3 | type`. Type 7 marks an empty square.
pub const NO_PIECE: u8 = 7;
pub const NO_SQ: u8 = 64;

pub const INF: i32 = 32000;
pub const MATE: i32 = 31000;
pub const MAX_PLY: usize = 240;
/// Scores at or beyond this bound are forced mates.
pub const MATE_BOUND: i32 = MATE - 256;
pub const NO_EVAL: i32 = -32001;

pub const FILE_A: Bb = 0x0101_0101_0101_0101;
pub const FILE_H: Bb = FILE_A << 7;
pub const RANK_1: Bb = 0xFF;
pub const RANK_3: Bb = 0xFF << 16;
pub const RANK_6: Bb = 0xFF << 40;
pub const RANK_8: Bb = 0xFF << 56;

#[inline(always)]
pub const fn bit(sq: usize) -> Bb {
    1u64 << sq
}

#[inline(always)]
pub fn has(b: Bb, sq: usize) -> bool {
    (b >> sq) & 1 != 0
}

#[inline(always)]
pub fn pop(b: &mut Bb) -> usize {
    let s = b.trailing_zeros() as usize;
    *b &= *b - 1;
    s
}

#[inline(always)]
pub const fn make_piece(color: usize, pt: usize) -> u8 {
    (color << 3 | pt) as u8
}

/// Dense 0..12 index of a piece.
#[inline(always)]
pub fn pidx(p: u8) -> usize {
    (p >> 3) as usize * 6 + (p & 7) as usize
}

pub mod flag {
    pub const QUIET: u16 = 0;
    pub const DOUBLE: u16 = 1;
    pub const CASTLE_K: u16 = 2;
    pub const CASTLE_Q: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EP: u16 = 5;
    /// Promotions are PROMO + (type - KNIGHT); bit 2 marks a capture as above.
    pub const PROMO: u16 = 8;
    pub const PROMO_CAP: u16 = 12;
}

/// from (6 bits) | to (6 bits) | flag (4 bits)
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: usize, to: usize, flag: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flag << 12)
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        (self.0 >> 6 & 63) as usize
    }
    /// Index for history tables. Moves of one piece end up next to each other,
    /// so scoring them touches few cache lines.
    #[inline(always)]
    pub fn from_to(self) -> usize {
        self.from() << 6 | self.to()
    }
    #[inline(always)]
    pub fn flag(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub fn is_none(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub fn is_some(self) -> bool {
        self.0 != 0
    }
    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.0 & 0x4000 != 0
    }
    #[inline(always)]
    pub fn is_promo(self) -> bool {
        self.0 & 0x8000 != 0
    }
    /// Captures and promotions.
    #[inline(always)]
    pub fn is_noisy(self) -> bool {
        self.0 & 0xC000 != 0
    }
    #[inline(always)]
    pub fn is_castle(self) -> bool {
        let f = self.flag();
        f == flag::CASTLE_K || f == flag::CASTLE_Q
    }
    #[inline(always)]
    pub fn promo_type(self) -> usize {
        (self.0 >> 12 & 3) as usize + KNIGHT
    }

    pub fn uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let mut s = format!("{}{}", sq_name(self.from()), sq_name(self.to()));
        if self.is_promo() {
            s.push(['n', 'b', 'r', 'q'][self.promo_type() - KNIGHT]);
        }
        s
    }
}

pub fn sq_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq & 7) as u8) as char, (b'1' + (sq >> 3) as u8) as char)
}

pub struct MoveList {
    m: [MaybeUninit<Move>; 256],
    pub n: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        MoveList { m: [const { MaybeUninit::uninit() }; 256], n: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.n < 256);
        unsafe { self.m.get_unchecked_mut(self.n).write(mv) };
        self.n += 1;
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        // The first n entries have been written by push().
        unsafe { std::slice::from_raw_parts(self.m.as_ptr() as *const Move, self.n) }
    }
}

/// Small deterministic generator (splitmix64), used for openings and tests.
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
