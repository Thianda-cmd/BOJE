//! Board state, legal move generation, static exchange evaluation, FEN.
//! The search copies a position and makes the move on the copy, so there is no
//! unmake.

use crate::attacks::*;
use crate::types::*;

pub struct Zobrist {
    pub psq: [[u64; 64]; 16],
    pub castle: [u64; 16],
    pub ep: [u64; 8],
    pub stm: u64,
}

const fn make_zobrist() -> Zobrist {
    let mut z = Zobrist { psq: [[0; 64]; 16], castle: [0; 16], ep: [0; 8], stm: 0 };
    let mut s: u64 = 0x424F_4A45; // "BOJE"
    const STEP: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut p = 0;
    while p < 16 {
        let mut q = 0;
        while q < 64 {
            s = s.wrapping_add(STEP);
            z.psq[p][q] = mix(s);
            q += 1;
        }
        p += 1;
    }
    let mut f = 0;
    while f < 8 {
        s = s.wrapping_add(STEP);
        z.ep[f] = mix(s);
        f += 1;
    }
    let mut r = 0;
    while r < 4 {
        s = s.wrapping_add(STEP);
        let k = mix(s);
        let mut i = 0;
        while i < 16 {
            if i >> r & 1 == 1 {
                z.castle[i] ^= k;
            }
            i += 1;
        }
        r += 1;
    }
    s = s.wrapping_add(STEP);
    z.stm = mix(s);
    z
}

pub static ZOB: Zobrist = make_zobrist();

const fn make_castle_mask() -> [u8; 64] {
    let mut m = [15u8; 64];
    m[0] = 15 & !2;
    m[4] = 15 & !3;
    m[7] = 15 & !1;
    m[56] = 15 & !8;
    m[60] = 15 & !12;
    m[63] = 15 & !4;
    m
}
static CASTLE_MASK: [u8; 64] = make_castle_mask();

/// For each piece the sets that it stands in, as bits: its kind (0 to 5) and its colour (6, 7), the order of the first 64 bytes of a `Position`. None for the empty square.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512cd", target_feature = "avx512dq", target_feature = "avx512vl"))]
static SETS_OF: [u8; 16] = {
    let mut t = [0; 16];
    let mut p = 0;
    while p < 16 {
        if p & 7 <= KING {
            t[p] = 1 << (p & 7) | 64 << (p >> 3);
        }
        p += 1;
    }
    t
};
/// And the keys that it is part of, in their order from `key` on, as `toggle` has them.
#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512cd", target_feature = "avx512dq", target_feature = "avx512vl"))]
static KEYS_OF: [u8; 16] = {
    let mut t = [0; 16];
    let mut p = 0;
    while p < 16 {
        let pt = p & 7;
        if pt == PAWN {
            t[p] = 1 | 2;
        } else if pt <= KING {
            let minor = pt <= BISHOP || pt == KING;
            t[p] = 1 | 4 << (p >> 3) | if minor { 16 } else { 0 } | if pt >= ROOK { 32 } else { 0 };
        }
        p += 1;
    }
    t
};

pub static SEE_VAL: [i32; 8] = [100, 320, 330, 500, 960, 0, 0, 0];

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Position {
    pub types: [Bb; 6],
    pub colors: [Bb; 2],
    pub board: [u8; 64],
    pub key: u64,
    pub pawn_key: u64,
    pub np_key: [u64; 2],
    pub minor_key: u64,
    pub major_key: u64,
    pub checkers: Bb,
    /// Pieces of the side to move that are pinned to their king.
    pub pinned: Bb,
    pub stm: u8,
    /// 1 = white O-O, 2 = white O-O-O, 4 = black O-O, 8 = black O-O-O.
    pub castling: u8,
    pub ep: u8,
    pub rule50: u8,
    /// Plies since the last null move, limits the repetition scan.
    pub since_null: u8,
    pub ply: u16,
}

/// Per-node attack information for ordering and check detection.
pub struct NodeInfo {
    /// Squares attacked by the opponent.
    pub threats: Bb,
    pub by_pawn: Bb,
    pub by_minor: Bb,
    pub by_rook: Bb,
    /// Squares from which each piece type of ours gives check.
    pub chk: [Bb; 6],
    /// Our pieces that shield their king from one of our sliders.
    pub disc: Bb,
    pub opp_king: usize,
}

/// Where the moves of a set of targets begin, see `Position::quiet_targets`.
#[derive(Clone, Copy)]
pub enum Origin {
    Square(usize),
    /// So far from the target: for pawns.
    Back(i8),
}

impl Position {
    pub fn empty() -> Position {
        Position {
            types: [0; 6],
            colors: [0; 2],
            board: [NO_PIECE; 64],
            key: 0,
            pawn_key: 0,
            np_key: [0; 2],
            minor_key: 0,
            major_key: 0,
            checkers: 0,
            pinned: 0,
            stm: 0,
            castling: 0,
            ep: NO_SQ,
            rule50: 0,
            since_null: 0,
            ply: 0,
        }
    }

    pub fn start() -> Position {
        Position::from_fen(START_FEN).unwrap()
    }

    #[inline(always)]
    pub fn occ(&self) -> Bb {
        self.colors[0] | self.colors[1]
    }
    #[inline(always)]
    pub fn of(&self, c: usize, pt: usize) -> Bb {
        self.colors[c] & self.types[pt]
    }
    #[inline(always)]
    pub fn king_sq(&self, c: usize) -> usize {
        self.of(c, KING).trailing_zeros() as usize
    }
    /// Does side `c` have anything besides king and pawns?
    #[inline(always)]
    pub fn has_pieces(&self, c: usize) -> bool {
        self.colors[c] & !(self.types[PAWN] | self.types[KING]) != 0
    }
    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }

    #[inline(always)]
    fn toggle(&mut self, p: u8, sq: usize) {
        let b = bit(sq);
        let pt = (p & 7) as usize;
        let c = (p >> 3) as usize;
        self.types[pt] ^= b;
        self.colors[c] ^= b;
        let z = ZOB.psq[p as usize][sq];
        self.key ^= z;
        if pt == PAWN {
            self.pawn_key ^= z;
        } else {
            self.np_key[c] ^= z;
            if pt <= BISHOP || pt == KING {
                self.minor_key ^= z;
            }
            if pt >= ROOK {
                self.major_key ^= z;
            }
        }
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let mut p = Position::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(format!("FEN needs at least two fields: {fen}"));
        }
        let (mut f, mut r) = (0usize, 7usize);
        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    if r == 0 {
                        return Err("too many ranks".into());
                    }
                    r -= 1;
                    f = 0;
                }
                '1'..='8' => f += ch as usize - '0' as usize,
                _ => {
                    let c = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    let pt = match ch.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => return Err(format!("bad piece {ch}")),
                    };
                    if f > 7 {
                        return Err("rank too long".into());
                    }
                    let sq = r * 8 + f;
                    let pc = make_piece(c, pt);
                    p.toggle(pc, sq);
                    p.board[sq] = pc;
                    f += 1;
                }
            }
        }
        if p.of(WHITE, KING).count_ones() != 1 || p.of(BLACK, KING).count_ones() != 1 {
            return Err("each side needs exactly one king".into());
        }
        // The evaluation and the move lists rely on it.
        if [WHITE, BLACK].iter().any(|&c| (0..6).map(|t| p.of(c, t).count_ones()).sum::<u32>() > 16 || p.of(c, PAWN).count_ones() > 8) {
            return Err("more than 16 men or 8 pawns on one side".into());
        }
        if (p.of(WHITE, PAWN) | p.of(BLACK, PAWN)) & 0xff00_0000_0000_00ff != 0 {
            return Err("a pawn on the first or last rank".into());
        }
        p.stm = if parts[1] == "b" { 1 } else { 0 };
        if p.stm == 1 {
            p.key ^= ZOB.stm;
        }
        if let Some(c) = parts.get(2) {
            for ch in c.chars() {
                let (b, k, rk, col) = match ch {
                    'K' => (1, 4, 7, WHITE),
                    'Q' => (2, 4, 0, WHITE),
                    'k' => (4, 60, 63, BLACK),
                    'q' => (8, 60, 56, BLACK),
                    _ => continue,
                };
                // Ignore rights that the piece placement contradicts.
                if p.board[k] == make_piece(col, KING) && p.board[rk] == make_piece(col, ROOK) {
                    p.castling |= b;
                }
            }
        }
        p.key ^= ZOB.castle[p.castling as usize];
        if let Some(e) = parts.get(3) {
            let b = e.as_bytes();
            if b.len() == 2 && (b'a'..=b'h').contains(&b[0]) && (b'1'..=b'8').contains(&b[1]) {
                let sq = (b[1] - b'1') as usize * 8 + (b[0] - b'a') as usize;
                let us = p.stm as usize;
                let cap = sq ^ 8;
                let want = if us == WHITE { 5 } else { 2 };
                if sq >> 3 == want
                    && p.board[cap] == make_piece(us ^ 1, PAWN)
                    && p.board[sq] == NO_PIECE
                    && t().pawn(us ^ 1, sq) & p.of(us, PAWN) != 0
                {
                    p.ep = sq as u8;
                    p.key ^= ZOB.ep[sq & 7];
                }
            }
        }
        p.rule50 = parts.get(4).and_then(|x| x.parse::<u32>().ok()).unwrap_or(0).min(200) as u8;
        let full: u32 = parts.get(5).and_then(|x| x.parse().ok()).unwrap_or(1).clamp(1, 5000);
        p.ply = ((full - 1) * 2 + p.stm as u32) as u16;
        p.since_null = p.rule50;
        p.refresh();
        // The side that just moved must not be in check.
        let us = p.stm as usize;
        if p.attacked(p.king_sq(us ^ 1), us, p.occ()) {
            return Err("side to move can capture the king".into());
        }
        Ok(p)
    }

    pub fn fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut e = 0;
            for f in 0..8 {
                let p = self.board[r * 8 + f];
                if p == NO_PIECE {
                    e += 1;
                } else {
                    if e > 0 {
                        s += &e.to_string();
                        e = 0;
                    }
                    let ch = ['p', 'n', 'b', 'r', 'q', 'k'][(p & 7) as usize];
                    s.push(if p >> 3 == 0 { ch.to_ascii_uppercase() } else { ch });
                }
            }
            if e > 0 {
                s += &e.to_string();
            }
            if r > 0 {
                s.push('/');
            }
        }
        s += if self.stm == 0 { " w " } else { " b " };
        if self.castling == 0 {
            s.push('-');
        }
        for (i, ch) in ['K', 'Q', 'k', 'q'].iter().enumerate() {
            if self.castling >> i & 1 != 0 {
                s.push(*ch);
            }
        }
        s.push(' ');
        s += &if self.ep == NO_SQ { "-".to_string() } else { sq_name(self.ep as usize) };
        s += &format!(" {} {}", self.rule50, self.ply / 2 + 1);
        s
    }

    /// Is `sq` attacked by side `by`, given occupancy `occ`?
    #[inline(always)]
    pub fn attacked(&self, sq: usize, by: usize, occ: Bb) -> bool {
        let tb = t();
        let them = self.colors[by];
        (tb.pawn(by ^ 1, sq) & self.types[PAWN] | tb.knight(sq) & self.types[KNIGHT] | tb.king(sq) & self.types[KING])
            & them
            != 0
            || bishop_hits(sq, occ, them & (self.types[BISHOP] | self.types[QUEEN])) != 0
            || rook_hits(sq, occ, them & (self.types[ROOK] | self.types[QUEEN])) != 0
    }

    /// Attackers of both colours.
    #[inline(always)]
    pub fn attackers_to(&self, sq: usize, occ: Bb) -> Bb {
        let tb = t();
        tb.pawn(BLACK, sq) & self.of(WHITE, PAWN)
            | tb.pawn(WHITE, sq) & self.of(BLACK, PAWN)
            | tb.knight(sq) & self.types[KNIGHT]
            | tb.king(sq) & self.types[KING]
            | bishop_attacks(sq, occ) & (self.types[BISHOP] | self.types[QUEEN])
            | rook_attacks(sq, occ) & (self.types[ROOK] | self.types[QUEEN])
    }

    /// Recompute checkers and pins for the side to move.
    #[inline(always)]
    fn refresh(&mut self) {
        let tb = t();
        let us = self.stm as usize;
        let them = us ^ 1;
        let k = self.king_sq(us);
        let occ = self.occ();
        let opp = self.colors[them];
        let bq = opp & (self.types[BISHOP] | self.types[QUEEN]);
        let rq = opp & (self.types[ROOK] | self.types[QUEEN]);
        self.checkers = tb.pawn(us, k) & opp & self.types[PAWN]
            | tb.knight(k) & opp & self.types[KNIGHT]
            | bishop_hits(k, occ, bq)
            | rook_hits(k, occ, rq);
        let mut snipers = bishop_hits(k, opp, bq) | rook_hits(k, opp, rq);
        let mut pinned = 0;
        while snipers != 0 {
            let s = pop(&mut snipers);
            let b = tb.between[k][s] & occ;
            if b != 0 && b & (b - 1) == 0 {
                pinned |= b;
            }
        }
        self.pinned = pinned;
    }

    // A profile-guided build puts copies of the functions marked like this into the search. That makes the AVX2 program 2% slower:
    // it has more code than the processor's first cache holds anyway.
    #[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f")), inline(never))]
    pub fn make(&mut self, mv: Move) {
        let us = self.stm as usize;
        let them = us ^ 1;
        let (from, to, fl) = (mv.from(), mv.to(), mv.flag());
        let p = self.board[from];
        let pt = (p & 7) as usize;

        if self.ep != NO_SQ {
            self.key ^= ZOB.ep[(self.ep & 7) as usize];
            self.ep = NO_SQ;
        }
        let cr = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
        if cr != self.castling {
            self.key ^= ZOB.castle[self.castling as usize] ^ ZOB.castle[cr as usize];
            self.castling = cr;
        }
        self.rule50 = self.rule50.saturating_add(1);
        self.since_null = self.since_null.saturating_add(1);

        if mv.is_capture() {
            let cs = if fl == flag::EP { to ^ 8 } else { to };
            let cp = self.board[cs];
            self.toggle(cp, cs);
            self.board[cs] = NO_PIECE;
            self.rule50 = 0;
        }
        self.toggle(p, from);
        self.board[from] = NO_PIECE;
        let placed = if mv.is_promo() { make_piece(us, mv.promo_type()) } else { p };
        self.toggle(placed, to);
        self.board[to] = placed;

        if pt == PAWN {
            self.rule50 = 0;
            if fl == flag::DOUBLE {
                let e = to ^ 8;
                // Only record the square if a capture is at least pseudo-legal.
                if t().pawn(us, e) & self.of(them, PAWN) != 0 {
                    self.ep = e as u8;
                    self.key ^= ZOB.ep[e & 7];
                }
            }
        } else if fl == flag::CASTLE_K || fl == flag::CASTLE_Q {
            let (rf, rt) = if fl == flag::CASTLE_K { (to + 1, to - 1) } else { (to - 2, to + 1) };
            let r = make_piece(us, ROOK);
            self.toggle(r, rf);
            self.toggle(r, rt);
            self.board[rf] = NO_PIECE;
            self.board[rt] = r;
        }
        self.stm = them as u8;
        self.key ^= ZOB.stm;
        self.ply += 1;
        self.refresh();
    }

    /// The position after a move. `make` on a copy, or for all moves but castling, promotions and en passant the same in whole registers (own): a position is
    /// three of them and eight bytes more. Each is read once, changed under masks and written once, and nothing has to be guessed about the
    /// kind of man. Checks and pins for the side to move next come from the eight rays of its king: the nearest men, and those behind them.
    #[inline(always)]
    pub fn after(&self, mv: Move) -> Position {
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512cd", target_feature = "avx512dq", target_feature = "avx512vl"))]
        if mv.flag() <= flag::DOUBLE || mv.flag() == flag::CAPTURE {
            use core::arch::x86_64::*;
            const _: () = assert!(std::mem::offset_of!(Position, types) == 0 && std::mem::offset_of!(Position, colors) == 48 && std::mem::offset_of!(Position, board) == 64 && std::mem::offset_of!(Position, key) == 128 && std::mem::offset_of!(Position, pinned) == 184);
            // Whoever gives a position one field more is stopped here by the compiler: it has to be written below, and compared in `after_matches`.
            let Position { types: _, colors: _, board: _, key: _, pawn_key: _, np_key: _, minor_key: _, major_key: _, checkers: _, pinned: _, stm: _, castling: _, ep: _, rule50: _, since_null: _, ply: _ } = *self;
            // SAFETY: AVX-512 is there; Position is repr(C) with sets, board and keys (checkers and pinned men behind them) of 64 bytes each, see above;
            // squares are below 64 and pieces below 16. Every field of `next` is written.
            unsafe {
                let mut next = std::mem::MaybeUninit::<Position>::uninit();
                let to_next = next.as_mut_ptr();
                let (from, to, us) = (mv.from(), mv.to(), self.stm as usize);
                let (man, victim) = (*self.board.get_unchecked(from) as usize & 15, *self.board.get_unchecked(to) as usize & 15);

                let mut side = ZOB.stm;
                if self.ep != NO_SQ {
                    side ^= ZOB.ep[(self.ep & 7) as usize];
                }
                let castling = self.castling & CASTLE_MASK[from] & CASTLE_MASK[to];
                if castling != self.castling {
                    side ^= ZOB.castle[self.castling as usize & 15] ^ ZOB.castle[castling as usize & 15];
                }
                let mut ep = NO_SQ;
                if mv.flag() == flag::DOUBLE {
                    let e = to ^ 8;
                    // Only record the square if a capture is at least pseudo-legal.
                    if t().pawn(us, e) & self.of(us ^ 1, PAWN) != 0 {
                        ep = e as u8;
                        side ^= ZOB.ep[e & 7];
                    }
                }

                let sets = _mm512_loadu_si512(self as *const Position as *const _);
                let sets = _mm512_mask_xor_epi64(sets, SETS_OF[man], sets, _mm512_set1_epi64((bit(from) | bit(to)) as i64));
                let sets = _mm512_mask_xor_epi64(sets, SETS_OF[victim], sets, _mm512_set1_epi64(bit(to) as i64));
                _mm512_storeu_si512(std::ptr::addr_of_mut!((*to_next).types) as *mut _, sets);
                let board = _mm512_loadu_si512(self.board.as_ptr() as *const _);
                let board = _mm512_mask_set1_epi8(board, bit(from), NO_PIECE as i8);
                let board = _mm512_mask_set1_epi8(board, bit(to), man as i8);
                _mm512_storeu_si512(std::ptr::addr_of_mut!((*to_next).board) as *mut _, board);

                // Rays from the king of the side to move next, upwards in the lower half of the register: the nearest man is the lowest bit there and
                // the highest one in the upper half.
                let nearest = |x: __m512i| {
                    let low = _mm512_and_si512(x, _mm512_sub_epi64(_mm512_setzero_si512(), x));
                    _mm512_mask_srlv_epi64(low, 0xF0, _mm512_set1_epi64(i64::MIN), _mm512_lzcnt_epi64(x))
                };
                let card = card(self.king_sq(us ^ 1));
                let occ = self.occ() & !bit(from) | bit(to);
                let men = _mm512_and_si512(_mm512_set1_epi64(occ as i64), _mm512_load_si512(card.ray.as_ptr() as *const _));
                let first = nearest(men);
                let second = nearest(_mm512_xor_si512(men, first));
                let mine = _mm512_permutexvar_epi64(_mm512_set1_epi64(6 + us as i64), sets);
                let one = _mm512_permutexvar_epi64(_mm512_setr_epi64(3, 3, 2, 2, 3, 3, 2, 2), sets);
                let queens = _mm512_permutexvar_epi64(_mm512_set1_epi64(QUEEN as i64), sets);
                // My men who move along each ray: rooks or bishops, and queens.
                let sliders = _mm512_and_si512(mine, _mm512_or_si512(one, queens));
                let checks = _mm512_and_si512(first, sliders);
                // The nearest man is not mine, and behind him stands such a man of mine.
                let pins = _mm512_maskz_andnot_epi64(_mm512_test_epi64_mask(second, sliders), mine, first);
                let x = _mm512_or_si512(_mm512_unpacklo_epi64(checks, pins), _mm512_unpackhi_epi64(checks, pins));
                let x = _mm256_or_si256(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x));
                let x = _mm_or_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
                // Checks by a pawn or a knight.
                let steps = _mm_set_epi64x(card.by[2] as i64, card.by[us] as i64);
                let near = _mm_and_si128(steps, _mm_and_si128(_mm512_castsi512_si128(sets), _mm512_castsi512_si128(mine)));
                let near = _mm_move_epi64(_mm_or_si128(near, _mm_unpackhi_epi64(near, near)));
                let checkers_pinned = _mm_or_si128(x, near);

                let z = ZOB.psq.get_unchecked(man);
                let moved = z.get_unchecked(from) ^ z.get_unchecked(to);
                let taken = *ZOB.psq.get_unchecked(victim).get_unchecked(to);
                let keys = _mm512_loadu_si512(std::ptr::addr_of!((*(self as *const Position)).key) as *const _);
                let keys = _mm512_mask_xor_epi64(keys, KEYS_OF[man], keys, _mm512_set1_epi64(moved as i64));
                let keys = _mm512_mask_xor_epi64(keys, KEYS_OF[victim], keys, _mm512_set1_epi64(taken as i64));
                let keys = _mm512_mask_xor_epi64(keys, 1, keys, _mm512_set1_epi64(side as i64));
                _mm512_storeu_si512(std::ptr::addr_of_mut!((*to_next).key) as *mut _, _mm512_inserti64x2::<3>(keys, checkers_pinned));

                (*to_next).stm = us as u8 ^ 1;
                (*to_next).castling = castling;
                (*to_next).ep = ep;
                (*to_next).rule50 = if man & 7 == PAWN || victim != NO_PIECE as usize { 0 } else { self.rule50.saturating_add(1) };
                (*to_next).since_null = self.since_null.saturating_add(1);
                (*to_next).ply = self.ply + 1;
                return next.assume_init();
            }
        }
        let mut next = *self;
        next.make(mv);
        next
    }

    /// Hash key after a move, exact except for castling, en passant, promotions
    /// and changed rights. Good enough to fetch the table entry early.
    #[inline(always)]
    pub fn key_after(&self, mv: Move) -> u64 {
        let (f, t) = (mv.from(), mv.to());
        let p = self.board[f] as usize;
        // Row 7 of the key table belongs to the empty square.
        let c = self.board[t] as usize;
        let gone = if c == NO_PIECE as usize { 0 } else { ZOB.psq[c][t] };
        let ep = if self.ep == NO_SQ { 0 } else { ZOB.ep[(self.ep & 7) as usize] };
        self.key ^ ZOB.stm ^ ZOB.psq[p][f] ^ ZOB.psq[p][t] ^ gone ^ ep
    }

    /// The key after a pass, see `make_null`.
    #[inline(always)]
    pub fn key_after_null(&self) -> u64 {
        self.key ^ ZOB.stm ^ if self.ep != NO_SQ { ZOB.ep[(self.ep & 7) as usize] } else { 0 }
    }

    pub fn make_null(&mut self) {
        if self.ep != NO_SQ {
            self.key ^= ZOB.ep[(self.ep & 7) as usize];
            self.ep = NO_SQ;
        }
        self.stm ^= 1;
        self.key ^= ZOB.stm;
        self.rule50 = self.rule50.saturating_add(1);
        self.since_null = 0;
        self.ply += 1;
        self.refresh();
    }

    #[inline(always)]
    fn emit(&self, l: &mut MoveList, from: usize, mut targets: Bb, opp: Bb) {
        while targets != 0 {
            let to = pop(&mut targets);
            let f = if has(opp, to) { flag::CAPTURE } else { flag::QUIET };
            l.push(Move::new(from, to, f));
        }
    }

    /// En passant can expose the king along a rank, so test it on the resulting
    /// occupancy.
    #[inline(always)]
    fn ep_legal(&self, from: usize) -> bool {
        let us = self.stm as usize;
        let ep = self.ep as usize;
        let cs = ep ^ 8;
        let k = self.king_sq(us);
        let occ = (self.occ() ^ bit(from) ^ bit(cs)) | bit(ep);
        let opp = self.colors[us ^ 1];
        if self.checkers & !bit(cs) & (self.types[KNIGHT] | self.types[PAWN]) != 0 {
            return false;
        }
        bishop_attacks(k, occ) & opp & (self.types[BISHOP] | self.types[QUEEN]) == 0
            && rook_attacks(k, occ) & opp & (self.types[ROOK] | self.types[QUEEN]) == 0
    }

    #[inline(always)]
    fn castle_ok(&self, king_side: bool) -> bool {
        let us = self.stm as usize;
        let base = us * 56;
        let right = (if king_side { 1u8 } else { 2 }) << (us * 2);
        if self.castling & right == 0 || self.checkers != 0 {
            return false;
        }
        let occ = self.occ();
        let them = us ^ 1;
        if king_side {
            occ & (0x60u64 << base) == 0
                && !self.attacked(base + 5, them, occ)
                && !self.attacked(base + 6, them, occ)
        } else {
            occ & (0x0Eu64 << base) == 0
                && !self.attacked(base + 3, them, occ)
                && !self.attacked(base + 2, them, occ)
        }
    }

    /// Strictly legal moves. NOISY = captures and promotions, QUIET = the rest.
    #[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f")), inline(never))]
    pub fn generate<const NOISY: bool, const QUIET: bool>(&self, l: &mut MoveList) {
        let tb = t();
        let us = self.stm as usize;
        let them = us ^ 1;
        let own = self.colors[us];
        let opp = self.colors[them];
        let occ = own | opp;
        let k = self.king_sq(us);

        let mut allowed = 0;
        if NOISY {
            allowed |= opp;
        }
        if QUIET {
            allowed |= !occ;
        }

        let mut kt = tb.king(k) & allowed;
        let no_king = occ ^ bit(k);
        while kt != 0 {
            let to = pop(&mut kt);
            if !self.attacked(to, them, no_king) {
                let f = if has(opp, to) { flag::CAPTURE } else { flag::QUIET };
                l.push(Move::new(k, to, f));
            }
        }
        let c = self.checkers;
        if c & c.wrapping_sub(1) != 0 {
            return; // double check
        }
        let mask = if c != 0 { tb.between[k][c.trailing_zeros() as usize] | c } else { !0 };
        let targets = allowed & mask;
        let pinned = self.pinned;

        // Pawns.
        let pawns = own & self.types[PAWN];
        let pin_ok = |from: usize, to: usize| !has(pinned, from) || has(tb.line[k][from], to);
        let (single, r3, last) = if us == WHITE {
            (pawns << 8 & !occ, RANK_3, RANK_8)
        } else {
            (pawns >> 8 & !occ, RANK_6, RANK_1)
        };
        let back: isize = if us == WHITE { -8 } else { 8 };
        let origin = |to: usize, d: isize| (to as isize + d) as usize;
        if NOISY {
            let mut pr = single & last & mask;
            while pr != 0 {
                let to = pop(&mut pr);
                let from = origin(to, back);
                if pin_ok(from, to) {
                    for x in (0..4).rev() {
                        l.push(Move::new(from, to, flag::PROMO + x));
                    }
                }
            }
            // d is the way back from the target to the pawn.
            let caps: [(Bb, isize); 2] = if us == WHITE {
                [((pawns & !FILE_A) << 7, -7), ((pawns & !FILE_H) << 9, -9)]
            } else {
                [((pawns & !FILE_A) >> 9, 9), ((pawns & !FILE_H) >> 7, 7)]
            };
            for (set, d) in caps {
                let mut b = set & opp & mask;
                while b != 0 {
                    let to = pop(&mut b);
                    let from = origin(to, d);
                    if !pin_ok(from, to) {
                        continue;
                    }
                    if has(last, to) {
                        for x in (0..4).rev() {
                            l.push(Move::new(from, to, flag::PROMO_CAP + x));
                        }
                    } else {
                        l.push(Move::new(from, to, flag::CAPTURE));
                    }
                }
            }
            if self.ep != NO_SQ {
                let ep = self.ep as usize;
                let mut b = tb.pawn(them, ep) & pawns;
                while b != 0 {
                    let from = pop(&mut b);
                    if self.ep_legal(from) {
                        l.push(Move::new(from, ep, flag::EP));
                    }
                }
            }
        }
        if QUIET {
            let mut b = single & !last & mask;
            while b != 0 {
                let to = pop(&mut b);
                let from = origin(to, back);
                if pin_ok(from, to) {
                    l.push(Move::new(from, to, flag::QUIET));
                }
            }
            let two = if us == WHITE { (single & r3) << 8 } else { (single & r3) >> 8 };
            let mut b = two & !occ & mask;
            while b != 0 {
                let to = pop(&mut b);
                let from = origin(to, 2 * back);
                if pin_ok(from, to) {
                    l.push(Move::new(from, to, flag::DOUBLE));
                }
            }
        }

        // A pinned knight never moves.
        let mut b = own & self.types[KNIGHT] & !pinned;
        while b != 0 {
            let from = pop(&mut b);
            self.emit(l, from, tb.knight(from) & targets, opp);
        }
        let mut b = own & (self.types[BISHOP] | self.types[QUEEN]);
        while b != 0 {
            let from = pop(&mut b);
            let mut a = bishop_attacks(from, occ) & targets;
            if has(pinned, from) {
                a &= tb.line[k][from];
            }
            self.emit(l, from, a, opp);
        }
        let mut b = own & (self.types[ROOK] | self.types[QUEEN]);
        while b != 0 {
            let from = pop(&mut b);
            let mut a = rook_attacks(from, occ) & targets;
            if has(pinned, from) {
                a &= tb.line[k][from];
            }
            self.emit(l, from, a, opp);
        }
        if QUIET && c == 0 {
            if self.castle_ok(true) {
                l.push(Move::new(k, k + 2, flag::CASTLE_K));
            }
            if self.castle_ok(false) {
                l.push(Move::new(k, k - 2, flag::CASTLE_Q));
            }
        }
    }

    /// The quiet moves as sets of targets, in the order of `generate`: `each` gets the kind of
    /// move (`flag`), its origin and the set, castling comes last. `threats` are the squares that
    /// the enemy attacks; our king must not shield any of them.
    #[inline(always)]
    pub fn quiet_targets(&self, threats: Bb, mut each: impl FnMut(u16, Origin, Bb)) {
        let tb = t();
        let us = self.stm as usize;
        let own = self.colors[us];
        let occ = self.occ();
        let k = self.king_sq(us);
        each(flag::QUIET, Origin::Square(k), tb.king(k) & !occ & !threats);
        let c = self.checkers;
        if c & c.wrapping_sub(1) != 0 {
            return; // double check
        }
        let mask = if c != 0 { tb.between[k][c.trailing_zeros() as usize] | c } else { !0 };
        let targets = !occ & mask;
        let pinned = self.pinned;

        // A pinned pawn can step forward only if the line of the pin is its file.
        let mut pawns = own & self.types[PAWN];
        let mut b = pawns & pinned;
        while b != 0 {
            let from = pop(&mut b);
            if tb.line[k][from] & (FILE_A << (from & 7)) == bit(from) {
                pawns ^= bit(from);
            }
        }
        let (one, two, back) = if us == WHITE {
            let one = pawns << 8 & !occ;
            (one, (one & RANK_3) << 8, -8)
        } else {
            let one = pawns >> 8 & !occ;
            (one, (one & RANK_6) >> 8, 8)
        };
        each(flag::QUIET, Origin::Back(back), one & !(RANK_1 | RANK_8) & mask);
        each(flag::DOUBLE, Origin::Back(2 * back), two & targets);

        let mut b = own & self.types[KNIGHT] & !pinned;
        while b != 0 {
            let from = pop(&mut b);
            each(flag::QUIET, Origin::Square(from), tb.knight(from) & targets);
        }
        macro_rules! sliders {
            ($pt:expr, $attacks:ident) => {
                let mut b = own & (self.types[$pt] | self.types[QUEEN]);
                while b != 0 {
                    let from = pop(&mut b);
                    let mut a = $attacks(from, occ) & targets;
                    if has(pinned, from) {
                        a &= tb.line[k][from];
                    }
                    each(flag::QUIET, Origin::Square(from), a);
                }
            };
        }
        sliders!(BISHOP, bishop_attacks);
        sliders!(ROOK, rook_attacks);
        if c == 0 {
            let rights = self.castling >> (us * 2) & 3;
            let base = us * 56;
            // Between king and rook all squares must be empty, and the enemy must not attack those
            // that the king crosses or reaches.
            if rights & 1 != 0 && (occ | threats) & 0x60 << base == 0 {
                each(flag::CASTLE_K, Origin::Square(k), bit(k + 2));
            }
            if rights & 2 != 0 && (occ & 0x0E << base) | (threats & 0x0C << base) == 0 {
                each(flag::CASTLE_Q, Origin::Square(k), bit(k - 2));
            }
        }
    }

    /// The captures as sets of targets, in the order of `generate`: `each` gets the origin and the set, also an empty one. False, and nothing
    /// is listed, where a pawn could promote or take en passant: `generate` does that. `threats` as in `quiet_targets`.
    #[inline(always)]
    pub fn capture_targets(&self, threats: Bb, mut each: impl FnMut(Origin, Bb)) -> bool {
        let tb = t();
        let us = self.stm as usize;
        let (own, opp) = (self.colors[us], self.colors[us ^ 1]);
        let pawns = own & self.types[PAWN];
        if pawns & (if us == WHITE { RANK_8 >> 8 } else { RANK_1 << 8 }) != 0 || self.ep != NO_SQ {
            return false;
        }
        let occ = own | opp;
        let k = self.king_sq(us);
        each(Origin::Square(k), tb.king(k) & opp & !threats);
        let c = self.checkers;
        if c & c.wrapping_sub(1) != 0 {
            return true; // double check
        }
        // In check only the checker can be taken.
        let targets = if c != 0 { c } else { opp };
        let pinned = self.pinned;

        // Pawns, by the way that they go. A pinned one can take only along the line of the pin.
        let (steps, mut free) = ([[7, 9], [-9, -7]][us], [pawns & !FILE_A, pawns & !FILE_H]);
        let mut b = pawns & pinned;
        while b != 0 {
            let from = pop(&mut b);
            for (free, step) in free.iter_mut().zip(steps) {
                // (Off the board only for pawns that are not in this set.)
                if !has(tb.line[k][from], (from as i32 + step as i32) as usize & 63) {
                    *free &= !bit(from);
                }
            }
        }
        let sets = if us == WHITE { [free[0] << 7, free[1] << 9] } else { [free[0] >> 9, free[1] >> 7] };
        each(Origin::Back(-steps[0]), sets[0] & targets);
        each(Origin::Back(-steps[1]), sets[1] & targets);

        let mut b = own & self.types[KNIGHT] & !pinned;
        while b != 0 {
            let from = pop(&mut b);
            each(Origin::Square(from), tb.knight(from) & targets);
        }
        macro_rules! sliders {
            ($pt:expr, $attacks:ident) => {
                let mut b = own & (self.types[$pt] | self.types[QUEEN]);
                while b != 0 {
                    let from = pop(&mut b);
                    let mut a = $attacks(from, occ) & targets;
                    if has(pinned, from) {
                        a &= tb.line[k][from];
                    }
                    each(Origin::Square(from), a);
                }
            };
        }
        sliders!(BISHOP, bishop_attacks);
        sliders!(ROOK, rook_attacks);
        true
    }

    pub fn legal_moves(&self) -> MoveList {
        let mut l = MoveList::new();
        self.generate::<true, true>(&mut l);
        l
    }

    /// Full legality test for a move that may come from another position (hash
    /// table, killer slot).
    #[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f")), inline(never))]
    pub fn is_legal(&self, mv: Move) -> bool {
        if mv.is_none() {
            return false;
        }
        let tb = t();
        let us = self.stm as usize;
        let (from, to, fl) = (mv.from(), mv.to(), mv.flag());
        let p = self.board[from];
        if p == NO_PIECE || (p >> 3) as usize != us {
            return false;
        }
        let pt = (p & 7) as usize;
        let k = self.king_sq(us);
        match fl {
            flag::CASTLE_K => return pt == KING && from == us * 56 + 4 && to == from + 2 && self.castle_ok(true),
            flag::CASTLE_Q => return pt == KING && from == us * 56 + 4 && to + 2 == from && self.castle_ok(false),
            flag::EP => {
                return pt == PAWN && self.ep as usize == to && has(tb.pawn(us, from), to) && self.ep_legal(from)
            }
            6 | 7 => return false,
            _ => {}
        }
        let target = self.board[to];
        if mv.is_capture() != (target != NO_PIECE) {
            return false;
        }
        if target != NO_PIECE && ((target >> 3) as usize == us || (target & 7) as usize == KING) {
            return false;
        }
        let occ = self.occ();
        if pt == PAWN {
            let last = if us == WHITE { 7 } else { 0 };
            if (to >> 3 == last) != mv.is_promo() {
                return false;
            }
            let up: isize = if us == WHITE { 8 } else { -8 };
            if mv.is_capture() {
                if !has(tb.pawn(us, from), to) {
                    return false;
                }
            } else if fl == flag::DOUBLE {
                let home = if us == WHITE { 1 } else { 6 };
                let mid = (from as isize + up) as usize;
                if from >> 3 != home || to as isize != from as isize + 2 * up || has(occ, mid) {
                    return false;
                }
            } else if to as isize != from as isize + up {
                return false;
            }
        } else if mv.is_promo() || fl == flag::DOUBLE || !has(piece_attacks(pt, from, occ), to) {
            return false;
        }
        if pt == KING {
            return !self.attacked(to, us ^ 1, occ ^ bit(from));
        }
        let c = self.checkers;
        if c != 0 {
            if c & (c - 1) != 0 {
                return false;
            }
            if !has(tb.between[k][c.trailing_zeros() as usize] | c, to) {
                return false;
            }
        }
        !has(self.pinned, from) || has(tb.line[k][from], to)
    }

    pub fn has_legal_move(&self) -> bool {
        self.legal_moves().n > 0
    }

    /// Type of the captured piece, or 7 for none.
    #[inline(always)]
    pub fn captured(&self, mv: Move) -> usize {
        if mv.flag() == flag::EP {
            PAWN
        } else {
            (self.board[mv.to()] & 7) as usize
        }
    }

    /// `see_ge` at a node whose attacks are known. If the enemy attacks neither the origin nor the
    /// target of a move, nobody can take back, and what the move itself wins is all. (A slider that
    /// sees the target only once the origin is empty attacks the origin now.)
    #[inline(always)]
    pub fn see_ge_at(&self, mv: Move, threshold: i32, ni: &NodeInfo) -> bool {
        #[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
        if mv.flag() != flag::EP && !mv.is_castle() {
            let (from, to) = (mv.from(), mv.to());
            let mut next = (self.board[from] & 7) as usize;
            let mut bal = SEE_VAL[(self.board[to] & 7) as usize] - threshold;
            if mv.is_promo() {
                next = mv.promo_type();
                bal += SEE_VAL[next] - SEE_VAL[PAWN];
            }
            if bal < 0 {
                return false;
            }
            bal -= SEE_VAL[next];
            if bal >= 0 || !has(ni.threats, from) && !has(ni.threats, to) {
                return true;
            }
            // So much is short if my man is lost. If a cheaper one can take him, the enemy need not fear for that one. (A piece or a
            // rook that cheap may be pinned or a pawn: the sets hold all that are at most so much worth. Own.)
            let short = -bal;
            if has(ni.by_pawn, to) && short > SEE_VAL[PAWN] || has(ni.by_minor, to) && short > SEE_VAL[BISHOP] || has(ni.by_rook, to) && short > SEE_VAL[ROOK] {
                return false;
            }
            return self.exchange(from, to, bal);
        }
        if has(ni.threats, mv.from()) || has(ni.threats, mv.to()) || mv.flag() == flag::EP {
            return self.see_ge(mv, threshold);
        }
        // An empty square is worth nothing.
        let mut won = SEE_VAL[(self.board[mv.to()] & 7) as usize];
        if mv.is_promo() {
            won += SEE_VAL[mv.promo_type()] - SEE_VAL[PAWN];
        }
        won >= threshold
    }

    /// `see_ge` from the first answer of the enemy on: `bal` is what is won if my man on `to` is lost, less than 0. Who attacks the square
    /// is found on its eight rays at once, the cheapest man of a side by one comparison with all kinds (own); the order of the exchange is the same.
    #[cfg(all(target_feature = "avx512f", target_feature = "avx512cd", target_feature = "avx512vl"))]
    #[inline(never)]
    fn exchange(&self, from: usize, to: usize, mut bal: i32) -> bool {
        use core::arch::x86_64::*;
        // SAFETY: AVX-512 is there; `types` and `colors` are the first 64 bytes of a position (repr(C), see `after`).
        unsafe {
            let card = card(to);
            // The nearest man in each direction, opposite ones in one number: file, rank, both diagonals.
            let nearest = |occ: Bb| {
                let occ = _mm256_set1_epi64x(occ as i64);
                let up = _mm256_and_si256(occ, _mm256_load_si256(card.ray.as_ptr() as *const _));
                let down = _mm256_and_si256(occ, _mm256_load_si256(card.ray.as_ptr().add(4) as *const _));
                let up = _mm256_and_si256(up, _mm256_sub_epi64(_mm256_setzero_si256(), up));
                _mm256_or_si256(up, _mm256_srlv_epi64(_mm256_set1_epi64x(i64::MIN), _mm256_lzcnt_epi64(down)))
            };
            let any = |x: __m256i| {
                let x = _mm_or_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
                _mm_cvtsi128_si64(_mm_or_si128(x, _mm_unpackhi_epi64(x, x))) as Bb
            };
            let sets = _mm512_loadu_si512(self as *const Position as *const _);
            let a = _mm512_permutexvar_epi64(_mm512_setr_epi64(3, 3, 2, 2, 0, 0, 1, 5), sets);
            let b = _mm512_permutexvar_epi64(_mm512_setr_epi64(4, 4, 4, 4, 6, 7, 1, 5), sets);
            // Who takes along these lines: rooks and queens twice, bishops and queens twice.
            let along = _mm512_castsi512_si256(_mm512_or_si512(a, b));
            // White's pawns, Black's pawns, knights, kings: the order of `Card::by`.
            let near = _mm512_extracti64x4_epi64::<1>(_mm512_and_si512(a, b));
            let mut occ = (self.occ() ^ bit(from)) | bit(to);
            let first = _mm256_and_si256(nearest(occ), along);
            let mut att = any(_mm256_or_si256(first, _mm256_and_si256(near, _mm256_load_si256(card.by.as_ptr() as *const _)))) & occ;
            let us = self.stm as usize;
            let mut side = us ^ 1;
            loop {
                let mine = att & self.colors[side];
                if mine == 0 {
                    break;
                }
                // (Bit 5 is there for the compiler: there always is a man.)
                let pt = (_mm512_test_epi64_mask(sets, _mm512_set1_epi64(mine as i64)) | 1 << KING).trailing_zeros() as usize;
                side ^= 1;
                bal = -bal - 1 - SEE_VAL[pt];
                if bal >= 0 {
                    // A king may not capture into a remaining attack.
                    if pt == KING && att & self.colors[side] != 0 {
                        side ^= 1;
                    }
                    break;
                }
                let b = mine & self.types[pt];
                occ ^= b & b.wrapping_neg();
                // Behind a knight nobody waits.
                if pt != KNIGHT {
                    att |= any(_mm256_and_si256(nearest(occ), along));
                }
                att &= occ;
            }
            side != us
        }
    }

    /// Does the exchange started by `mv` win at least `threshold`?
    /// The way of counting is that of Ethereal by Andrew Grant.
    #[cfg_attr(all(target_feature = "avx2", not(target_feature = "avx512f")), inline(never))]
    pub fn see_ge(&self, mv: Move, threshold: i32) -> bool {
        if mv.is_castle() {
            return threshold <= 0;
        }
        let us = self.stm as usize;
        let (from, to) = (mv.from(), mv.to());
        let mut next = (self.board[from] & 7) as usize;
        let mut bal = -threshold;
        if mv.is_capture() {
            bal += SEE_VAL[self.captured(mv)];
        }
        if mv.is_promo() {
            next = mv.promo_type();
            bal += SEE_VAL[next] - SEE_VAL[PAWN];
        }
        if bal < 0 {
            return false;
        }
        bal -= SEE_VAL[next];
        if bal >= 0 {
            return true;
        }
        let mut occ = (self.occ() ^ bit(from)) | bit(to);
        if mv.flag() == flag::EP {
            occ ^= bit(to ^ 8);
        }
        let bq = self.types[BISHOP] | self.types[QUEEN];
        let rq = self.types[ROOK] | self.types[QUEEN];
        let mut att = self.attackers_to(to, occ) & occ;
        let mut side = us ^ 1;
        loop {
            let mine = att & self.colors[side];
            if mine == 0 {
                break;
            }
            let mut pt = PAWN;
            while mine & self.types[pt] == 0 {
                pt += 1;
            }
            side ^= 1;
            bal = -bal - 1 - SEE_VAL[pt];
            if bal >= 0 {
                // A king may not capture into a remaining attack.
                if pt == KING && att & self.colors[side] != 0 {
                    side ^= 1;
                }
                break;
            }
            let b = mine & self.types[pt];
            occ ^= b & b.wrapping_neg();
            if pt == PAWN || pt == BISHOP || pt == QUEEN {
                att |= bishop_attacks(to, occ) & bq;
            }
            if pt == ROOK || pt == QUEEN {
                att |= rook_attacks(to, occ) & rq;
            }
            att &= occ;
        }
        side != us
    }

    /// Squares the opponent attacks: with pawns; with minor pieces or less; with
    /// rooks or less; with anything.
    #[inline(always)]
    fn enemy_attacks(&self) -> [Bb; 4] {
        let tb = t();
        let us = self.stm as usize;
        let them = us ^ 1;
        let opp = self.colors[them];
        // Our king does not shield the squares behind it.
        let occ_x = self.occ() ^ self.of(us, KING);
        let by_pawn = pawn_set_attacks(them, opp & self.types[PAWN]);
        let mut by_minor = by_pawn;
        let mut b = opp & self.types[KNIGHT];
        while b != 0 {
            by_minor |= tb.knight(pop(&mut b));
        }
        let mut b = opp & self.types[BISHOP];
        while b != 0 {
            by_minor |= bishop_attacks(pop(&mut b), occ_x);
        }
        let mut by_rook = by_minor;
        let mut b = opp & self.types[ROOK];
        while b != 0 {
            by_rook |= rook_attacks(pop(&mut b), occ_x);
        }
        let mut threats = by_rook | tb.king(self.king_sq(them));
        let mut b = opp & self.types[QUEEN];
        while b != 0 {
            let s = pop(&mut b);
            threats |= bishop_attacks(s, occ_x) | rook_attacks(s, occ_x);
        }
        [by_pawn, by_minor, by_rook, threats]
    }

    pub fn node_info(&self) -> NodeInfo {
        self.node_info_from(self.enemy_attacks())
    }

    /// The same, with the result of `enemy_attacks` already known.
    pub fn node_info_from(&self, [by_pawn, by_minor, by_rook, threats]: [Bb; 4]) -> NodeInfo {
        let tb = t();
        let us = self.stm as usize;
        let them = us ^ 1;
        let own = self.colors[us];
        let occ = self.occ();
        let ok = self.king_sq(them);
        let bc = bishop_attacks(ok, occ);
        let rc = rook_attacks(ok, occ);
        let bq = own & (self.types[BISHOP] | self.types[QUEEN]);
        let rq = own & (self.types[ROOK] | self.types[QUEEN]);
        // Look through our own first blockers to find sliders behind them.
        let mut snipers = bishop_attacks(ok, occ ^ (bc & own)) & bq & !bc
            | rook_attacks(ok, occ ^ (rc & own)) & rq & !rc;
        let mut disc = 0;
        while snipers != 0 {
            let s = pop(&mut snipers);
            disc |= tb.between[ok][s] & own;
        }
        NodeInfo {
            threats,
            by_pawn,
            by_minor,
            by_rook,
            chk: [tb.pawn(them, ok), tb.knight(ok), bc, rc, bc | rc, 0],
            disc,
            opp_king: ok,
        }
    }

    /// The same from all that an evaluation with facts has found out.
    #[inline(always)]
    pub fn node_info_known(&self, a: &crate::facts::Attacks) -> NodeInfo {
        let tb = t();
        let us = self.stm as usize;
        let them = us ^ 1;
        let ok = self.king_sq(them);
        let [by_pawn, by_minor, by_rook, threats] = a.by[them];
        let (bc, rc) = (a.diagonal[them], a.line[them]);
        NodeInfo {
            threats,
            by_pawn,
            by_minor,
            by_rook,
            chk: [tb.pawn(them, ok), tb.knight(ok), bc, rc, bc | rc, 0],
            disc: a.discover & self.colors[us],
            opp_king: ok,
        }
    }

    /// For each piece type of the side to move the squares from which it attacks an enemy
    /// piece that it would gladly take: worth more than itself, or defended by nobody.
    pub fn prey(&self, ni: &NodeInfo) -> [Bb; 6] {
        let them = self.stm as usize ^ 1;
        let occ = self.occ();
        let mut men = self.colors[them] & !(self.types[PAWN] | self.types[KING]);
        let mut hit = [0; 6];
        hit[PAWN] = pawn_set_attacks(them, men);
        while men != 0 {
            let s = pop(&mut men);
            let pt = (self.board[s] & 7) as usize;
            let free = !has(ni.threats, s);
            if free || pt >= ROOK {
                let d = bishop_attacks(s, occ);
                hit[KNIGHT] |= t().knight(s);
                hit[BISHOP] |= d;
                if free || pt == QUEEN {
                    let r = rook_attacks(s, occ);
                    hit[ROOK] |= r;
                    if free {
                        hit[QUEEN] |= d | r;
                    }
                }
            }
        }
        hit
    }

    /// Does a legal move give check?
    #[inline(always)]
    pub fn gives_check(&self, mv: Move, ni: &NodeInfo) -> bool {
        let (from, to, fl) = (mv.from(), mv.to(), mv.flag());
        let pt = if mv.is_promo() { mv.promo_type() } else { (self.board[from] & 7) as usize };
        if has(ni.chk[pt], to) {
            return true;
        }
        if has(ni.disc, from) && !has(t().line[ni.opp_king][from], to) {
            return true;
        }
        match fl {
            flag::CASTLE_K => has(ni.chk[ROOK], to - 1),
            flag::CASTLE_Q => has(ni.chk[ROOK], to + 1),
            flag::EP => {
                let us = self.stm as usize;
                let occ = (self.occ() ^ bit(from) ^ bit(to ^ 8)) | bit(to);
                let own = self.colors[us];
                bishop_attacks(ni.opp_king, occ) & own & (self.types[BISHOP] | self.types[QUEEN]) != 0
                    || rook_attacks(ni.opp_king, occ) & own & (self.types[ROOK] | self.types[QUEEN]) != 0
            }
            _ if mv.is_promo() => {
                // The promoting pawn no longer blocks the line through its square.
                let occ = (self.occ() ^ bit(from)) | bit(to);
                has(piece_attacks(pt, to, occ), ni.opp_king)
            }
            _ => false,
        }
    }

    /// Neither side can possibly win: bare kings or a single minor piece.
    pub fn insufficient(&self) -> bool {
        if self.types[PAWN] | self.types[ROOK] | self.types[QUEEN] != 0 {
            return false;
        }
        (self.types[KNIGHT] | self.types[BISHOP]).count_ones() <= 1
    }

    pub fn parse_move(&self, s: &str) -> Option<Move> {
        let l = self.legal_moves();
        let x = s.to_ascii_lowercase();
        l.as_slice().iter().copied().find(|m| m.uci() == x)
    }

    pub fn perft(&self, depth: u32) -> u64 {
        let l = self.legal_moves();
        if depth == 0 {
            return 1;
        }
        if depth == 1 {
            return l.n as u64;
        }
        let mut n = 0;
        for &m in l.as_slice() {
            let mut c = *self;
            c.make(m);
            n += c.perft(depth - 1);
        }
        n
    }
}

/// Reversible piece moves indexed by the hash difference they cause. If the
/// current key differs from an earlier one by exactly such a move, the side to
/// move can repeat that position. (Known idea, due to Marcel van Kervinck; this
/// version uses plain open addressing.)
pub struct Reversible {
    /// The highest bits of each key and a 1, or 0 where the table is empty. Nearly every search ends
    /// here, and this table is an eighth of the other one.
    short: [u8; 8192],
    key: [u64; 8192],
    sq: [(u8, u8); 8192],
}

impl Reversible {
    fn build() -> Box<Reversible> {
        let mut r = Box::new(Reversible { short: [0; 8192], key: [0; 8192], sq: [(0, 0); 8192] });
        for c in 0..2 {
            for pt in KNIGHT..=KING {
                let z = &ZOB.psq[make_piece(c, pt) as usize];
                for a in 0..64 {
                    for b in a + 1..64 {
                        if has(piece_attacks(pt, a, 0), b) {
                            let k = z[a] ^ z[b] ^ ZOB.stm;
                            let mut i = k as usize & 8191;
                            while r.key[i] != 0 {
                                i = (i + 1) & 8191;
                            }
                            r.key[i] = k;
                            r.sq[i] = (a as u8, b as u8);
                            r.short[i] = Self::short(k);
                        }
                    }
                }
            }
        }
        r
    }

    #[inline(always)]
    fn short(k: u64) -> u8 {
        (k >> 56) as u8 | 1
    }

    #[inline(always)]
    fn find(&self, k: u64) -> Option<(usize, usize)> {
        let mut i = k as usize & 8191;
        loop {
            if self.short[i] == Self::short(k) && self.key[i] == k {
                let (a, b) = self.sq[i];
                return Some((a as usize, b as usize));
            }
            if self.short[i] == 0 {
                return None;
            }
            i = (i + 1) & 8191;
        }
    }
}

static mut REVERSIBLE: *const Reversible = std::ptr::null();

/// Runs after the attack tables are ready.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe { REVERSIBLE = Box::into_raw(Reversible::build()) });
}

impl Position {
    /// Can the side to move repeat a position that arose inside the search?
    /// `keys` ends with the current key, `ply` is the distance from the root.
    #[inline(always)]
    /// With `own` the man that differs must belong to the side to move: three moves of the
    /// opponent can add up to one such move as well, and then nobody can go back.
    pub fn can_repeat(&self, keys: &[u64], ply: usize, own: bool) -> bool {
        let n = keys.len();
        let lim = (self.rule50.min(self.since_null) as usize).min(n - 1).min(ply.saturating_sub(1));
        if lim < 3 {
            return false;
        }
        // What the opponent's moves since the earlier position have changed, as a difference of keys. One move of my own man can
        // only bring that position back if this is nothing (publicly known, Stockfish asks it too). The keys of the line
        // lie side by side in memory; the table is nearly never read any more, and it was too far away to be read for nothing.
        let mut theirs = self.key ^ keys[n - 2] ^ ZOB.stm;
        let mut i = 3;
        while i <= lim {
            theirs ^= keys[n - i] ^ keys[n - 1 - i] ^ ZOB.stm;
            if own && theirs != 0 {
                i += 2;
                continue;
            }
            if let Some((a, b)) = unsafe { &*REVERSIBLE }.find(self.key ^ keys[n - 1 - i]) {
                if t().between[a][b] & self.occ() == 0 {
                    let man = if self.board[a] != NO_PIECE { self.board[a] } else { self.board[b] };
                    if !own || man >> 3 == self.stm {
                        return true;
                    }
                }
            }
            i += 2;
        }
        false
    }
}

/// Size of a training record, see docs/FORMATS.md.
pub const REC: usize = 32;

/// Encode a position. `result` is filled in once the game is over.
pub fn encode(p: &Position, score: i32, seval: i32, flags: u8, depth: i32) -> [u8; REC] {
    let mut r = [0u8; REC];
    let occ = p.occ();
    r[..8].copy_from_slice(&occ.to_le_bytes());
    let mut b = occ;
    let mut i = 0;
    while b != 0 {
        let s = pop(&mut b);
        r[8 + i / 2] |= p.board[s] << (4 * (i % 2));
        i += 1;
    }
    r[24..26].copy_from_slice(&(score as i16).to_le_bytes());
    r[26..28].copy_from_slice(&(seval as i16).to_le_bytes());
    r[29] = p.stm | flags;
    r[30] = p.rule50;
    r[31] = depth.clamp(0, 255) as u8;
    r
}

impl Position {
    /// A position from its parts, None if a side does not have exactly one king.
    pub fn from_parts(board: &[u8; 64], stm: u8, castling: u8, ep: u8, rule50: u8, ply: u16) -> Option<Position> {
        let mut p = Position::empty();
        for (s, &pc) in board.iter().enumerate() {
            if pc != NO_PIECE {
                p.toggle(pc, s);
                p.board[s] = pc;
            }
        }
        if p.of(0, KING).count_ones() != 1 || p.of(1, KING).count_ones() != 1 {
            return None;
        }
        (p.stm, p.castling, p.ep, p.rule50, p.ply) = (stm, castling, ep, rule50, ply);
        p.refresh();
        Some(p)
    }
}

/// The position of a training record. Castling rights and the en passant square
/// are not stored. In real games a king and a rook at home still have the right in
/// 99.2% of all cases, so it is assumed: without it a search would judge a quarter of
/// the training positions as if nobody could castle any more.
pub fn decode(r: &[u8]) -> Position {
    let mut p = Position::empty();
    let mut b = u64::from_le_bytes(r[..8].try_into().unwrap());
    let mut i = 0;
    while b != 0 {
        let s = pop(&mut b);
        let pc = r[8 + i / 2] >> (4 * (i % 2)) & 15;
        p.toggle(pc, s);
        p.board[s] = pc;
        i += 1;
    }
    p.stm = r[29] & 1;
    if p.stm == 1 {
        p.key ^= ZOB.stm;
    }
    for (right, k, rk, c) in [(1, 4, 7, WHITE), (2, 4, 0, WHITE), (4, 60, 63, BLACK), (8, 60, 56, BLACK)] {
        if p.board[k] == make_piece(c, KING) && p.board[rk] == make_piece(c, ROOK) {
            p.castling |= right;
        }
    }
    p.key ^= ZOB.castle[p.castling as usize];
    p.rule50 = r[30];
    // Without a king `refresh` would read behind the tables of attacks, now or after a move that takes him.
    assert!(p.of(WHITE, KING).count_ones() == 1 && p.of(BLACK, KING).count_ones() == 1, "a training record without a king: the file is damaged");
    // What `from_fen` refuses as well, because the evaluation and the move lists rely on it (one record in five with a wrong bit is such a board).
    let men = |c: usize| p.colors[c].count_ones() <= 16 && p.of(c, PAWN).count_ones() <= 8;
    assert!(men(WHITE) && men(BLACK) && p.types[PAWN] & 0xff00_0000_0000_00ff == 0, "a training record with too many men or a pawn on the first or last rank: the file is damaged");
    p.refresh();
    let us = p.stm as usize;
    assert!(!p.attacked(p.king_sq(us ^ 1), us, p.occ()), "a training record in which a king can be taken: the file is damaged");
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `after` and `make` give the same position in every field: all legal moves of random games.
    #[test]
    fn after_matches() {
        crate::init();
        let mut rng = Rng(25);
        let (mut made, mut checks, mut pins, mut steps, mut rights) = (0, 0, 0, 0, 0);
        for f in crate::bench::FENS {
            for _ in 0..100 {
                let mut p = Position::from_fen(f).unwrap();
                for _ in 0..80 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    for &m in l.as_slice() {
                        let (mut a, b) = (p, p.after(m));
                        a.make(m);
                        assert_eq!((a.types, a.colors, a.board), (b.types, b.colors, b.board), "{} {}", p.fen(), m.uci());
                        assert_eq!((a.key, a.pawn_key, a.np_key, a.minor_key, a.major_key), (b.key, b.pawn_key, b.np_key, b.minor_key, b.major_key), "{} {}", p.fen(), m.uci());
                        assert_eq!((a.checkers, a.pinned), (b.checkers, b.pinned), "{} {}", p.fen(), m.uci());
                        assert_eq!((a.stm, a.castling, a.ep, a.rule50, a.since_null, a.ply), (b.stm, b.castling, b.ep, b.rule50, b.since_null, b.ply), "{} {}", p.fen(), m.uci());
                        made += 1;
                        checks += (b.checkers != 0) as usize;
                        pins += (b.pinned != 0) as usize;
                        steps += (b.ep != NO_SQ) as usize;
                        rights += (b.castling != p.castling) as usize;
                    }
                    p.make(l.as_slice()[rng.below(l.n)]);
                }
            }
        }
        assert!(made > 2_000_000 && checks > 10_000 && pins > 10_000 && steps > 1000 && rights > 1000, "{made} {checks} {pins} {steps} {rights}");
    }

    /// With the attacks of the position known, the exchange count has the same results as the plain one: all legal moves of random games, many limits.
    #[test]
    fn exchange_matches() {
        crate::init();
        let mut rng = Rng(24);
        let (mut asked, mut yes) = (0usize, 0usize);
        for f in crate::bench::FENS {
            for _ in 0..40 {
                let mut p = Position::from_fen(f).unwrap();
                for _ in 0..80 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    let ni = p.node_info();
                    for &m in l.as_slice() {
                        for limit in [0, 1, -(rng.below(1200) as i32), rng.below(700) as i32, -18 * (rng.below(9) as i32).pow(2), 100 - 10 * rng.below(20) as i32] {
                            let plain = p.see_ge(m, limit);
                            assert_eq!(p.see_ge_at(m, limit, &ni), plain, "{} {} {limit}", p.fen(), m.uci());
                            asked += 1;
                            yes += plain as usize;
                        }
                    }
                    p.make(l.as_slice()[rng.below(l.n)]);
                }
            }
        }
        assert!(asked > 5_000_000 && yes > asked / 4 && yes < asked / 4 * 3, "{asked} {yes}");
    }

    /// The question about the opponent's moves changes no answer: against the plain look into the table at every distance.
    #[test]
    fn repeats_match() {
        crate::init();
        let mut rng = Rng(23);
        let (mut asked, mut yes) = (0, 0);
        for f in crate::bench::FENS {
            for _ in 0..60 {
                let mut p = Position::from_fen(f).unwrap();
                let (mut keys, mut line) = (vec![p.key], vec![]);
                for _ in 0..80 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    // Every second time the last move of the same side is taken back if that is possible.
                    let back = line.len().checked_sub(2).map(|i: usize| line[i]).map(|m: Move| Move::new(m.to(), m.from(), flag::QUIET));
                    let m = back.filter(|m| rng.below(2) == 0 && l.as_slice().contains(m)).unwrap_or(l.as_slice()[rng.below(l.n)]);
                    p.make(m);
                    line.push(m);
                    keys.push(p.key);
                    let (n, ply) = (keys.len(), rng.below(keys.len() + 2));
                    let lim = (p.rule50.min(p.since_null) as usize).min(n - 1).min(ply.saturating_sub(1));
                    let plain = (3..=lim).step_by(2).any(|i| {
                        unsafe { &*REVERSIBLE }.find(p.key ^ keys[n - 1 - i]).is_some_and(|(a, b)| {
                            let man = if p.board[a] != NO_PIECE { p.board[a] } else { p.board[b] };
                            t().between[a][b] & p.occ() == 0 && man >> 3 == p.stm
                        })
                    });
                    assert_eq!(p.can_repeat(&keys, ply, true), plain, "{} ply {ply}", p.fen());
                    asked += 1;
                    yes += plain as usize;
                }
            }
        }
        assert!(asked > 50_000 && yes > 5_000 && yes < asked / 2, "{asked} {yes}");
    }

    #[test]
    fn reversible_moves_are_found_and_nothing_else() {
        crate::init();
        let r = Reversible::build();
        let all: std::collections::HashMap<u64, (u8, u8)> = r.key.iter().copied().zip(r.sq).filter(|x| x.0 != 0).collect();
        assert_eq!(all.len(), 3668);
        let mut rng = Rng(5);
        for (&k, &(a, b)) in &all {
            assert_eq!(r.find(k), Some((a as usize, b as usize)));
            // The same place in the table and the same short form, but another key.
            for _ in 0..50 {
                let other = k ^ (rng.next() & 0x00FF_FFFF_FFFF_E000);
                assert_eq!(r.find(other).is_some(), all.contains_key(&other));
            }
        }
        for _ in 0..1_000_000 {
            let k = rng.next();
            assert_eq!(r.find(k).is_some(), all.contains_key(&k));
        }
    }
}
