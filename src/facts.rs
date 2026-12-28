//! Facts about attacks for the last neurons of a network of format 3: what a
//! piece-square network has to work out for itself. That a network may be told about
//! attacks is a publicly known idea; the choice of these groups is our own. They are
//! described one by one in docs/FORMATS.md.
//!
//! All rows are found from scratch for every evaluation. A search evaluates about
//! half of its nodes, the nearest evaluated ancestor is three plies away on average,
//! and half of the rows have changed by then, so keeping them up to date would save
//! little.

use crate::attacks::*;
use crate::position::Position;
use crate::threats::knight_set_attacks;
use crate::types::*;

/// Pawns by the pawns near them: 72 forms.
pub const FORM: u32 = 8;
/// Passed, isolated and doubled pawns.
pub const PAWNS: u32 = 16;
/// How many squares around a king each kind of enemy man attacks.
pub const SHELTER: u32 = 32;
/// Attacked men by cheapest attacker, defended or not (always there).
pub const STATE: u32 = 1024;
/// How many free squares each kind of man attacks.
pub const REACH: u32 = 2048;
/// From how many squares each kind of man could safely give check.
pub const CHECKS: u32 = 4096;
/// Men alone between a king and an enemy slider.
pub const PINS: u32 = 8192;
/// Pieces that a pawn step would attack.
pub const PUSH: u32 = 16384;

/// Passed pawns by what is ahead of them.
pub const PASSER: u32 = 1 << 15;
/// Finer states of attacked men: cheapest attacker, cheapest defender, whether there are
/// two kinds of each.
pub const FINER: u32 = 1 << 25;

/// (bit, number of rows in the file), in the order of the file. The bits are those in its head.
const GROUPS: [(u32, usize); 10] = [
    (STATE, 6144),
    (FORM, 72 * 96),
    (PAWNS, 384),
    (SHELTER, 120),
    (REACH, 320),
    (CHECKS, 24),
    (PINS, 1536),
    (PUSH, 768),
    (PASSER, 640),
    (FINER, 64 * 640),
];

/// Everything this program can find out.
pub const ALL: u32 = STATE | FORM | PAWNS | SHELTER | REACH | CHECKS | PINS | PUSH | PASSER | FINER;

/// Rows of a group in memory. Shelter has a second row for every number, for what does not fit into the first one (see
/// `Net::nothing_near` in nnue.rs). The finer states have none of their own there: a man has
/// one state, so the rows of the file are added up once for each of the 64. They leave out
/// the kings, which have none.
const fn rows(bits: u32, g: (u32, usize)) -> usize {
    if bits & g.0 == 0 || g.0 == FINER {
        0
    } else if g.0 == STATE {
        if bits & FINER != 0 { 64 * 640 } else { 8 * 768 }
    } else if g.0 == SHELTER {
        2 * g.1
    } else {
        g.1
    }
}

/// Number of rows of a set of groups in memory. The row behind them is empty.
pub const fn size(bits: u32) -> usize {
    let (mut n, mut i) = (0, 0);
    while i < GROUPS.len() {
        n += rows(bits, GROUPS[i]);
        i += 1;
    }
    n
}

/// First row of a group in memory.
pub const fn at(bits: u32, group: u32) -> usize {
    let (mut n, mut i) = (0, 0);
    while GROUPS[i].0 != group {
        n += rows(bits, GROUPS[i]);
        i += 1;
    }
    n
}

/// How many rows at the front may have weights beyond 63, being sums of two.
pub const fn wide(bits: u32) -> usize {
    if bits & FINER != 0 { 64 * 640 } else { 0 }
}

/// Number of rows of a set of groups in a file.
pub fn in_file(bits: u32) -> usize {
    GROUPS.iter().filter(|g| bits & g.0 != 0).map(|g| g.1).sum()
}

/// For every row in memory of a program for the groups `build`, the rows of a file with the
/// groups `file` that it is the sum of. The attacked men are in every file.
pub fn parts(file: u32, build: u32) -> Vec<[Option<usize>; 2]> {
    let (file, build) = (file | STATE, build | STATE);
    let first = |group: u32| (file & group != 0).then(|| GROUPS.iter().take_while(|g| g.0 != group).filter(|g| file & g.0 != 0).map(|g| g.1).sum::<usize>());
    let mut all = Vec::with_capacity(size(build));
    for g in GROUPS.iter().filter(|g| build & g.0 != 0 && g.0 != FINER) {
        for r in 0..rows(build, *g) {
            all.push(if g.0 == STATE && build & FINER != 0 {
                let (state, man) = (r / 640, r % 640);
                let (attacker, defender) = (state / 16, state / 4 % 4);
                [Some((2 * attacker + (defender > 0) as usize) * 768 + man + man / 320 * 64), first(FINER).map(|x| x + man * 64 + state)]
            } else {
                [first(g.0).filter(|_| r < g.1).map(|x| x + r), None]
            });
        }
    }
    all
}

/// Room for the rows of one view. At most 187 facts are true at once (30 attacked men and an
/// empty row, 16 forms of pawns, 48 for isolated, doubled and passed ones, 12 around the kings,
/// 10 numbers of free squares, 8 of checks, 16 pins, 30 pawn steps, 16 passed pawns), and 12 second rows around the kings; the fast
/// version writes 32 at a time, and `add_facts` puts up to three empty rows behind them.
pub const MOST: usize = 224;

/// Attack sets that the search needs as well, see `Position::node_info_known`.
/// Sliders stop at kings, too; that matters only when a king is in check, and then
/// nothing is evaluated.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Attacks {
    /// Squares attacked by each colour: by pawns, by pawns and minor pieces, by
    /// these and rooks, by anything.
    pub by: [[Bb; 4]; 2],
    /// What a rook, a bishop would attack from the square of each king.
    pub line: [Bb; 2],
    pub diagonal: [Bb; 2],
    /// Men that stand alone between the enemy king and a slider of their own side.
    pub discover: Bb,
}

/// Rows of the active facts, as White and as Black see them, in the same order.
pub struct Rows {
    pub row: [[u16; MOST]; 2],
    pub n: usize,
    /// So many at the front are finer states, always an even number (see `wide`).
    pub wide: usize,
    /// By kind of man: from this number of squares near a king on, the second row of the number is needed as well; and the
    /// same for every word of the numbers in the fast version. A program for the network sets them.
    second: [u16; 6],
    lanes: [u16; 32],
}

impl Rows {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Rows {
        Rows { row: [[0; MOST]; 2], n: 0, wide: 0, second: [u16::MAX; 6], lanes: [u16::MAX; 32] }
    }

    /// See `second`.
    pub fn set_second(&mut self, by_kind: [u16; 6]) {
        self.second = by_kind;
        self.lanes = [u16::MAX; 32];
        for (j, k) in [ROOK, ROOK, QUEEN, QUEEN, BISHOP, BISHOP, KNIGHT, KNIGHT].into_iter().enumerate() {
            self.lanes[4 * j] = by_kind[k];
        }
        for (word, k) in [(3, PAWN), (7, PAWN), (11, KING), (15, KING)] {
            self.lanes[word] = by_kind[k];
        }
    }
}

/// Squares ahead of a set of men on their files, without their own.
#[inline(always)]
fn ahead(c: usize, x: Bb) -> Bb {
    if c == WHITE {
        let x = x << 8;
        let x = x | x << 8;
        let x = x | x << 16;
        x | x << 32
    } else {
        let x = x >> 8;
        let x = x | x >> 8;
        let x = x | x >> 16;
        x | x >> 32
    }
}

#[inline(always)]
fn beside(x: Bb) -> Bb {
    (x & !FILE_A) >> 1 | (x & !FILE_H) << 1
}

/// Finds the active facts of the groups `BITS` for both views. `flip[v]` turns a square into the view of colour v (ranks for Black, files if the king
/// stands on e to h). Also what `info` wants to know.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
pub fn collect<const BITS: u32>(p: &Position, flip: [u8; 2], out: &mut Rows, info: &mut Attacks) {
    #[cfg(all(
        target_feature = "bmi2",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
        target_feature = "avx512vbmi2",
        target_feature = "avx512vpopcntdq",
        target_feature = "gfni"
    ))]
    return fast::collect::<BITS>(p, flip, out, info);
    #[cfg(not(all(
        target_feature = "bmi2",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
        target_feature = "avx512vbmi2",
        target_feature = "avx512vpopcntdq",
        target_feature = "gfni"
    )))]
    collect_plain::<BITS>(p, flip, out, info)
}

/// Number of a man in the view of colour v: 64 squares for each of 12 kinds.
#[inline(always)]
fn man(p: &Position, flip: [u8; 2], v: usize, sq: usize) -> usize {
    let pc = p.board[sq] as usize;
    (((pc >> 3) ^ v) * 6 + (pc & 7)) * 64 + (sq ^ flip[v] as usize)
}

/// The pawns of colour c that no enemy pawn can stop or take on their way.
#[inline(always)]
fn passed(c: usize, pawns: [Bb; 2]) -> Bb {
    let enemy = ahead(c ^ 1, pawns[c ^ 1]);
    pawns[c] & !(enemy | beside(enemy))
}

/// Adds rows to the lists of both views; `$row` gives the row for the view of colour v.
macro_rules! emit {
    ($out:expr, $first:expr, |$v:ident| $row:expr) => {{
        for $v in 0..2usize {
            $out.row[$v][$out.n] = ($first + $row) as u16;
        }
        $out.n += 1;
    }};
}
/// The same for every square of a set.
macro_rules! each {
    ($out:expr, $first:expr, $set:expr, |$v:ident, $s:ident| $row:expr) => {{
        let mut b: Bb = $set;
        while b != 0 {
            let $s = pop(&mut b);
            emit!($out, $first, |$v| $row);
        }
    }};
}

/// `collect` for every processor, without tables of attacks.
pub fn collect_plain<const BITS: u32>(p: &Position, flip: [u8; 2], out: &mut Rows, info: &mut Attacks) {
    let tb = t();
    let occ = p.occ();
    let kings = [p.king_sq(WHITE), p.king_sq(BLACK)];
    let of = |c: usize, pt: usize| p.colors[c] & p.types[pt];
    let pawns = [of(WHITE, PAWN), of(BLACK, PAWN)];
    out.n = 0;

    // ---- attack sets by colour and kind
    let hits = [WHITE, BLACK].map(|c| {
        [
            pawn_set_attacks(c, pawns[c]),
            knight_set_attacks(of(c, KNIGHT)),
            diagonals(of(c, BISHOP), !occ),
            lines(of(c, ROOK), !occ),
            lines(of(c, QUEEN), !occ) | diagonals(of(c, QUEEN), !occ),
            tb.king[kings[c]],
        ]
    });
    for c in 0..2 {
        let h: &[Bb; 6] = &hits[c];
        let minor = h[PAWN] | h[KNIGHT] | h[BISHOP];
        let rook = minor | h[ROOK];
        info.by[c] = [h[PAWN], minor, rook, rook | h[QUEEN] | h[KING]];
    }
    let any = [info.by[0][3], info.by[1][3]];
    // The men that stand alone between a king and an enemy slider.
    let alone = [0, 1].map(|c| {
        let (k, foe) = (bit(kings[c]), p.colors[c ^ 1]);
        let (l, d) = (lines(k, !occ), diagonals(k, !occ));
        (info.line[c], info.diagonal[c]) = (l, d);
        let (rooks, bishops) = (foe & (p.types[ROOK] | p.types[QUEEN]) & !l, foe & (p.types[BISHOP] | p.types[QUEEN]) & !d);
        let mut x = 0;
        if rooks != 0 {
            x |= lines(k, !(occ ^ (l & occ))) & rooks;
        }
        if bishops != 0 {
            x |= diagonals(k, !(occ ^ (d & occ))) & bishops;
        }
        let mut men = 0;
        while x != 0 {
            men |= tb.between[kings[c]][pop(&mut x)] & occ;
        }
        men
    });
    info.discover = alone[0] & p.colors[1] | alone[1] & p.colors[0];

    // ---- men
    let both = [twice(&hits[0]), twice(&hits[1])];
    for c in 0..2 {
        let (own, foe, friend) = (p.colors[c], &info.by[c ^ 1], &info.by[c]);
        each!(out, 0, own & foe[3] & !p.types[KING], |v, s| {
            let class = 3 - has(foe[0], s) as usize - has(foe[1], s) as usize - has(foe[2], s) as usize;
            if BITS & FINER != 0 {
                let guard = if has(friend[3], s) { 3 - has(friend[0], s) as usize - has(friend[1], s) as usize } else { 0 };
                let state = class * 16 + guard * 4 + has(both[c ^ 1], s) as usize * 2 + has(both[c], s) as usize;
                state * 640 + man(p, flip, v, s) - (c ^ v) * 64
            } else {
                (2 * class + has(any[c], s) as usize) * 768 + man(p, flip, v, s)
            }
        });
    }
    out.wide = 0;
    if BITS & FINER != 0 {
        if out.n % 2 == 1 {
            emit!(out, size(BITS), |_v| 0);
        }
        out.wide = out.n;
    }
    for c in 0..2 {
        let (own, foe) = (p.colors[c], &info.by[c ^ 1]);
        if BITS & PINS != 0 {
            each!(out, at(BITS, PINS), alone[c] & own, |v, s| man(p, flip, v, s));
            each!(out, at(BITS, PINS), alone[c] & !own, |v, s| 768 + man(p, flip, v, s));
        }
        if BITS & PUSH != 0 {
            let hit = stepped_on(c, pawns[c ^ 1], occ, hits[c][PAWN]) & own & !(p.types[PAWN] | p.types[KING]) & !foe[0];
            each!(out, at(BITS, PUSH), hit, |v, s| man(p, flip, v, s));
        }
        if BITS & FORM != 0 {
            let sets = forms(c, pawns, [hits[0][PAWN], hits[1][PAWN]]);
            each!(out, at(BITS, FORM), pawns[c], |v, s| {
                let form: usize = sets.iter().zip(FORM_STEPS).map(|(a, step)| has(*a, s) as usize * step).sum();
                form * 96 + (c ^ v) * 48 + (s ^ flip[v] as usize) - 8
            });
        }
        if BITS & PAWNS != 0 {
            let first = at(BITS, PAWNS);
            let place = |v: usize, s: usize| (c ^ v) * 64 + (s ^ flip[v] as usize);
            let (isolated, doubled) = weak(c, pawns[c]);
            each!(out, first, passed(c, pawns), |v, s| place(v, s));
            each!(out, first, isolated, |v, s| 128 + place(v, s));
            each!(out, first, doubled, |v, s| 256 + place(v, s));
        }
        if BITS & PASSER != 0 {
            let [a, b, d] = way_ahead(c, passed(c, pawns), p.colors, foe[3]);
            each!(out, at(BITS, PASSER), passed(c, pawns), |v, s| {
                let state = has(a, s) as usize + 2 * has(b, s) as usize + 4 * has(d, s) as usize;
                state * 128 + (c ^ v) * 64 + (s ^ flip[v] as usize)
            });
        }
    }

    // ---- numbers
    for c in 0..2 {
        let foe = c ^ 1;
        if BITS & SHELTER != 0 {
            let ring = hits[c][KING] | bit(kings[c]);
            for (k, h) in hits[foe].iter().enumerate() {
                let x = (h & ring).count_ones() as usize;
                // No row for 0: it is in the bias.
                if x > 0 {
                    emit!(out, at(BITS, SHELTER), |v| ((c ^ v) * 6 + k) * 10 + x);
                }
                if x >= out.second[k] as usize {
                    emit!(out, at(BITS, SHELTER) + 120, |v| ((c ^ v) * 6 + k) * 10 + x);
                }
            }
        }
        if BITS & REACH != 0 {
            let free = !p.colors[c] & !hits[foe][PAWN];
            for k in KNIGHT..=KING {
                if hits[c][k] != 0 {
                    let x = (hits[c][k] & free).count_ones().min(31) as usize;
                    emit!(out, at(BITS, REACH), |v| ((c ^ v) * 5 + k - 1) * 32 + x);
                }
            }
        }
        if BITS & CHECKS != 0 {
            let safe = !p.colors[c] & !any[foe];
            let (l, d) = (info.line[foe], info.diagonal[foe]);
            for (i, from) in [tb.knight[kings[foe]], d, l, d | l].into_iter().enumerate() {
                let x = (hits[c][KNIGHT + i] & from & safe).count_ones().min(3) as usize;
                if x > 0 {
                    emit!(out, at(BITS, CHECKS), |v| ((c ^ v) * 4 + i) * 3 + x - 1);
                }
            }
        }
    }
}

/// Squares that at least two kinds of men attack.
#[inline(always)]
fn twice(kinds: &[Bb; 6]) -> Bb {
    let (mut once, mut two) = (kinds[0], 0);
    for x in &kinds[1..] {
        two |= once & x;
        once |= x;
    }
    two
}

/// The form of a pawn is a number: 0 to 5 for its own pawns on the files beside it (0 only
/// further ahead, 1 none at all, 2 further back, 3 level with it, 4 guarding it, 5 both of
/// these), 6 if an enemy pawn is ahead on one of those files, 12 if one is in its reach, 18 if
/// one is ahead on its own file, 36 if an own pawn is ahead there. For the pawns of colour c,
/// these are the sets that add 1, 2, 4, 6, 12, 18 and 36.
#[inline(always)]
fn forms(c: usize, pawns: [Bb; 2], by_pawn: [Bb; 2]) -> [Bb; 7] {
    let own = pawns[c];
    let foe = ahead(c ^ 1, pawns[c ^ 1]);
    let (level, guarded, reach) = (beside(own), by_pawn[c], by_pawn[c ^ 1]);
    let (before, behind) = (ahead(c, own), ahead(c ^ 1, own));
    let back = beside(own | before);
    let none = !(back | beside(behind));
    [none | level, back & !guarded, guarded, beside(foe) & !reach, reach, foe, behind].map(|x| x & own)
}
const FORM_STEPS: [usize; 7] = [1, 2, 4, 6, 12, 18, 36];

/// Pawns without own ones on the files beside them, and pawns with an own one ahead.
#[inline(always)]
fn weak(c: usize, x: Bb) -> (Bb, Bb) {
    let (up, down) = (ahead(WHITE, x), ahead(BLACK, x));
    (x & !beside(x | up | down), x & if c == WHITE { down } else { up })
}

/// What passed pawns of colour c have ahead of them, as the bits of a number: 0 an enemy
/// man, 1 an own man, 2 a square that the enemy attacks, 3 trouble further on, 4 nothing
/// at all up to the last rank.
#[inline(always)]
fn way_ahead(c: usize, x: Bb, men: [Bb; 2], hit: Bb) -> [Bb; 3] {
    let back = |x: Bb| if c == WHITE { x >> 8 } else { x << 8 };
    let trouble = men[0] | men[1] | hit;
    let foe = x & back(men[c ^ 1]);
    let own = x & back(men[c]);
    let free = x & !ahead(c ^ 1, trouble);
    let hit = x & back(hit) & !foe & !own;
    let far = x & !(foe | own | free | hit);
    [own | far, hit | far, free]
}

#[inline(always)]
fn lines(s: Bb, empty: Bb) -> Bb {
    if s == 0 {
        return 0;
    }
    ray(s, empty, 8, true, !0) | ray(s, empty, 8, false, !0) | ray(s, empty, 1, true, !FILE_A) | ray(s, empty, 1, false, !FILE_H)
}

#[inline(always)]
fn diagonals(s: Bb, empty: Bb) -> Bb {
    if s == 0 {
        return 0;
    }
    ray(s, empty, 9, true, !FILE_A) | ray(s, empty, 7, true, !FILE_H) | ray(s, empty, 7, false, !FILE_A) | ray(s, empty, 9, false, !FILE_H)
}

/// Squares that enemy pawns would attack after one step or two, to squares that are
/// empty and not hit by the pawns of colour c.
#[inline(always)]
fn stepped_on(c: usize, foe: Bb, occ: Bb, hit: Bb) -> Bb {
    let to = if c == BLACK {
        let one = foe << 8 & !occ;
        one | (one & RANK_3) << 8 & !occ
    } else {
        let one = foe >> 8 & !occ;
        one | (one & RANK_6) >> 8 & !occ
    };
    pawn_set_attacks(c ^ 1, to & !hit)
}

/// All squares that a set of men sees in one direction, `by` squares up (left
/// shift) or down; found by doubling the distance three times.
#[inline(always)]
fn ray(from: Bb, empty: Bb, by: u32, left: bool, keep: Bb) -> Bb {
    let go = |x: Bb, n: u32| if left { x << n } else { x >> n };
    let way = empty & keep;
    let from = from | way & go(from, by);
    let way = way & go(way, by);
    let from = from | way & go(from, 2 * by);
    let way = way & go(way, 2 * by);
    let from = from | way & go(from, 4 * by);
    go(from, by) & keep
}

/// The same in 512-bit registers, all men at once.
#[cfg(all(
    target_feature = "bmi2",
    target_feature = "avx512bw",
    target_feature = "avx512vl",
    target_feature = "avx512vbmi",
    target_feature = "avx512vbmi2",
    target_feature = "avx512vpopcntdq",
    target_feature = "gfni"
))]
mod fast {
    use super::*;
    use core::arch::x86_64::*;

    const A: i64 = FILE_A as i64;
    const H: i64 = FILE_H as i64;
    const R1: i64 = RANK_1 as i64;
    const R8: i64 = RANK_8 as i64;

    #[repr(C, align(64))]
    struct Table<T>(T);

    /// Number of a man's kind in the view of colour v, times 64, by piece code, if each side
    /// has so many kinds (one: pawns only; five: no kings).
    const fn kinds(v: usize, many: usize) -> [u16; 16] {
        let mut t = [0u16; 16];
        let mut pc = 0;
        while pc < 16 {
            t[pc] = ((((pc >> 3) ^ v) * many + if many > 1 { pc & 7 } else { 0 }) * 64) as u16;
            pc += 1;
        }
        t
    }
    static KIND: Table<[[u16; 16]; 2]> = Table([kinds(0, 6), kinds(1, 6)]);
    static KIND_5: Table<[[u16; 16]; 2]> = Table([kinds(0, 5), kinds(1, 5)]);
    static PAWN_KIND: Table<[[u16; 16]; 2]> = Table([kinds(0, 1), kinds(1, 1)]);

    /// For pawns among 48 squares of each side.
    const fn small(v: usize) -> [u16; 16] {
        let mut t = [0u16; 16];
        let mut pc = 0;
        while pc < 16 {
            t[pc] = (((pc >> 3) ^ v) * 48).wrapping_sub(8) as u16;
            pc += 1;
        }
        t
    }
    static SMALL: Table<[[u16; 16]; 2]> = Table([small(0), small(1)]);

    const fn squares() -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            t[i] = i as u8;
            i += 1;
        }
        t
    }
    static SQUARES: Table<[u8; 64]> = Table(squares());

    /// Where the count in word i goes, in the view of colour v: words 4 j .. 4 j + 3
    /// belong to the set in lane j of `collect`. For the sets of rooks, queens,
    /// bishops and knights (White's, Black's) these are: around the other king, free
    /// squares, safe checks; the fourth word has what is left (see there).
    const fn places(bits: u32, v: usize) -> [u16; 32] {
        let kinds = [ROOK, QUEEN, BISHOP, KNIGHT];
        let mut t = [0u16; 32];
        let mut j = 0;
        while j < 8 {
            let (k, c) = (kinds[j / 2], j % 2);
            let (us, them) = (c ^ v, c ^ v ^ 1);
            t[4 * j] = (at(bits, SHELTER) + (them * 6 + k) * 10) as u16;
            t[4 * j + 1] = (at(bits, REACH) + (us * 5 + k - 1) * 32) as u16;
            t[4 * j + 2] = (at(bits, CHECKS) + (us * 4 + k - 1) * 3 - 1) as u16;
            t[4 * j + 3] = match j / 2 {
                0 => at(bits, SHELTER) + them * 60,             // pawns around the king
                1 => at(bits, SHELTER) + (them * 6 + KING) * 10, // the kings themselves
                2 => at(bits, REACH) + (us * 5 + KING - 1) * 32, // their free squares
                _ => 0,
            } as u16;
            j += 1;
        }
        t
    }
    struct For<const BITS: u32>;
    impl<const BITS: u32> For<BITS> {
        const PLACES: Table<[[u16; 32]; 2]> = Table([places(BITS, 0), places(BITS, 1)]);
    }
    /// Turns Black's half of a pair of sets upside down.
    const TURN: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 15, 14, 13, 12, 11, 10, 9, 8];

    /// Gathers rank r of eight sets, x0 y0 x1 y1 x2 y2 x3 y3, in group r of eight bytes, in the
    /// order that the matrix product wants: from the last to the first of x0..x3, y0..y3.
    const fn ranks() -> [u8; 64] {
        let mut t = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            let (r, k) = (i / 8, 7 - i % 8);
            t[i] = ((if k < 4 { 2 * k } else { 2 * k - 7 }) * 8 + r) as u8;
            i += 1;
        }
        t
    }
    static RANKS: Table<[u8; 64]> = Table(ranks());

    /// The number of a form by the seven sets it is made of (see `forms`).
    const fn form_numbers() -> [u8; 128] {
        let mut t = [0u8; 128];
        let mut i = 0;
        while i < 7 * 128 {
            if i % 128 >> (i / 128) & 1 != 0 {
                t[i % 128] += FORM_STEPS[i / 128] as u8;
            }
            i += 1;
        }
        t
    }
    static FORMS: Table<[u8; 128]> = Table(form_numbers());

    const fn limits() -> [u16; 32] {
        let mut t = [64u16; 32];
        let mut j = 0;
        while j < 8 {
            t[4 * j + 1] = 31;
            t[4 * j + 2] = 3;
            j += 1;
        }
        t
    }
    static LIMITS: Table<[u16; 32]> = Table(limits());

    /// Without branches that depend on the position, and without big tables.
    #[inline(always)]
    pub fn collect<const BITS: u32>(p: &Position, flip: [u8; 2], out: &mut Rows, info: &mut Attacks) {
        let tb = t();
        let occ = p.occ();
        let kings = [p.king_sq(WHITE), p.king_sq(BLACK)];
        let of = |c: usize, pt: usize| p.colors[c] & p.types[pt];
        unsafe {
            // ---- lines: a register holds four lines and four diagonals, filled by
            // doubling the distance three times (as in threats.rs). The moves are
            // rotations to the left; `keep` clears what wrapped around the ranks.
            let or = |a, b| _mm512_or_si512(a, b);
            let and = |a, b| _mm512_and_si512(a, b);
            let set = |x: Bb| _mm512_set1_epi64(x as i64);
            let one = _mm512_setr_epi64(8, 56, 1, 63, 9, 55, 7, 57);
            let two = _mm512_add_epi64(one, one);
            let four = _mm512_add_epi64(two, two);
            let keep = _mm512_setr_epi64(!R1, !R8, !A, !H, !(A | R1), !(H | R8), !(H | R1), !(A | R8));
            let way = and(set(!occ), keep);
            let way2 = and(way, _mm512_rolv_epi64(way, one));
            let way4 = and(way2, _mm512_rolv_epi64(way2, two));
            let grow = |from, way, by| _mm512_ternarylogic_epi64::<0xF8>(from, way, _mm512_rolv_epi64(from, by));
            let fill = |from: __m512i| {
                let x = grow(grow(grow(from, way, one), way2, two), way4, four);
                and(_mm512_rolv_epi64(x, one), keep)
            };
            let slow = [WHITE, BLACK].map(|c| _mm512_mask_set1_epi64(set(of(c, ROOK)), 0xF0, of(c, BISHOP) as i64));
            let queens = [WHITE, BLACK].map(|c| set(of(c, QUEEN)));
            let by_slow = slow.map(fill);
            let by_queen = if p.types[QUEEN] != 0 { queens.map(fill) } else { [_mm512_setzero_si512(); 2] };
            // A man stands alone between a king and an enemy slider if it is the first
            // one seen from both ends. Opposite directions are neighbouring lanes.
            let rays = kings.map(|k| fill(set(bit(k))));
            let alone = [WHITE, BLACK].map(|c| {
                let sliders = or(by_slow[c ^ 1], by_queen[c ^ 1]);
                _mm512_ternarylogic_epi64::<0x80>(rays[c], _mm512_shuffle_epi32::<0b01_00_11_10>(sliders), set(occ))
            });
            // Lines of x and y, then diagonals: x, y, x, y, x, y, x, y.
            let merge = |x: [__m512i; 2]| {
                let z = or(_mm512_unpacklo_epi64(x[0], x[1]), _mm512_unpackhi_epi64(x[0], x[1]));
                or(z, _mm512_shuffle_i64x2::<0b10_11_00_01>(z, z))
            };
            let both = |z| or(z, _mm512_shuffle_i64x2::<0b01_00_11_10>(z, z));

            // ---- the rest for both colours at once: pairs of sets, White's and Black's
            let two_of = |a: Bb, b: Bb| _mm_set_epi64x(b as i64, a as i64);
            let twice = |x: Bb| _mm_set1_epi64x(x as i64);
            let (and2, or2) = (|a, b| _mm_and_si128(a, b), |a, b| _mm_or_si128(a, b));
            let not = |a, b| _mm_andnot_si128(b, a); // a without b
            let or3 = |a, b, c| _mm_ternarylogic_epi64::<0xFE>(a, b, c);
            let add_both = |a, b, c| _mm_ternarylogic_epi64::<0xF8>(a, b, c); // a, and what is in b and c
            let but = |a, b, c| _mm_ternarylogic_epi64::<0x40>(a, b, c); // in a and b, not in c
            let only = |a, b, c| _mm_ternarylogic_epi64::<0x10>(a, b, c); // in a, not in b or c
            let swap = |x| _mm_shuffle_epi32::<0b01_00_11_10>(x);
            // x and y after steps to the left and to the right, without what wrapped around.
            let steps = |x, y| add_both(and2(x, twice(!FILE_H)), y, twice(!FILE_A));
            let beside = |x| steps(_mm_srli_epi64::<1>(x), _mm_slli_epi64::<1>(x));
            // With Black's half upside down, both sides' pawns go up.
            let turning = _mm_loadu_si128(TURN.as_ptr() as *const _);
            let turn = |x| _mm_shuffle_epi8(x, turning);

            let own = _mm_loadu_si128(p.colors.as_ptr() as *const _);
            let foe = swap(own);
            let men_of = |pt: usize| and2(own, twice(p.types[pt]));
            let pawns = men_of(PAWN);
            let up = turn(pawns);
            let guarded = steps(_mm_slli_epi64::<7>(up), _mm_slli_epi64::<9>(up)); // turned
            let knights = {
                let x = men_of(KNIGHT);
                let near = beside(x);
                let far = add_both(
                    and2(_mm_srli_epi64::<2>(x), twice(!(FILE_H | FILE_H >> 1))),
                    _mm_slli_epi64::<2>(x),
                    twice(!(FILE_A | FILE_A << 1)),
                );
                or2(or3(_mm_slli_epi64::<16>(near), _mm_srli_epi64::<16>(near), _mm_slli_epi64::<8>(far)), _mm_srli_epi64::<8>(far))
            };
            // Squares attacked by rooks, queens, bishops, knights, White's and Black's.
            let sets = _mm512_mask_blend_epi64(0b1100, merge(by_slow), both(merge(by_queen)));
            let rook = _mm512_castsi512_si128(sets);
            let queen = _mm512_extracti64x2_epi64::<1>(sets);
            let bishop = _mm512_extracti64x2_epi64::<2>(sets);
            let sets = _mm512_inserti64x2::<3>(sets, knights);
            let king = two_of(tb.king[kings[0]], tb.king[kings[1]]);
            // Attacked by pawns, also by minor pieces, also by rooks, by anything.
            let by0 = turn(guarded);
            let by1 = or3(by0, knights, bishop);
            let by2 = or2(by1, rook);
            let by3 = or3(by2, queen, king);
            let to = info.by.as_mut_ptr() as *mut __m128i;
            _mm_storeu_si128(to, _mm_unpacklo_epi64(by0, by1));
            _mm_storeu_si128(to.add(1), _mm_unpacklo_epi64(by2, by3));
            _mm_storeu_si128(to.add(2), _mm_unpackhi_epi64(by0, by1));
            _mm_storeu_si128(to.add(3), _mm_unpackhi_epi64(by2, by3));
            // The same by the other side.
            let (foe0, foe1, foe2, foe3) = (swap(by0), swap(by1), swap(by2), swap(by3));
            let lines = merge(rays);
            _mm_storeu_si128(info.line.as_mut_ptr() as *mut _, _mm512_castsi512_si128(lines));
            _mm_storeu_si128(info.diagonal.as_mut_ptr() as *mut _, _mm512_extracti64x2_epi64::<2>(lines));
            let alone = _mm512_castsi512_si128(both(merge(alone)));
            let discover = and2(alone, foe);
            info.discover = _mm_cvtsi128_si64(or2(discover, swap(discover))) as Bb;

            // ---- numbers, all with four instructions that count
            let ring = swap(or2(king, men_of(KING))); // around the other king
            let free = _mm_ternarylogic_epi64::<0x03>(own, foe0, foe0);
            let safe = _mm_ternarylogic_epi64::<0x03>(own, foe3, foe3);
            // From where the men of a set would give check to the other king.
            let swapped = _mm512_shuffle_epi32::<0b01_00_11_10>(lines);
            let from = _mm512_mask_blend_epi64(0b1100, swapped, both(swapped));
            let from = _mm512_inserti64x2::<3>(from, two_of(tb.knight[kings[1]], tb.knight[kings[0]]));
            let count = |x| _mm512_popcnt_epi64(x);
            let near = count(and(sets, _mm512_broadcast_i64x2(ring)));
            let open = count(and(sets, _mm512_broadcast_i64x2(free)));
            let checks = count(_mm512_ternarylogic_epi64::<0x80>(sets, from, _mm512_broadcast_i64x2(safe)));
            // Pawns near the other king, the king itself near it, free squares of the king.
            let rest = _mm512_inserti64x2::<1>(_mm512_zextsi128_si512(and2(by0, ring)), and2(king, ring));
            let rest = count(_mm512_inserti64x2::<2>(rest, and2(king, free)));
            let counts = _mm512_ternarylogic_epi64::<0xFE>(near, _mm512_slli_epi64::<16>(open), _mm512_slli_epi64::<32>(checks));
            let counts = or(counts, _mm512_slli_epi64::<48>(rest));
            let counts = _mm512_min_epu16(counts, _mm512_load_si512(LIMITS.0.as_ptr() as *const _));
            // Free squares count only where there are such men, checks and squares near a king from one on.
            let mut used = 0;
            let mut again = 0;
            if BITS & SHELTER != 0 {
                used |= 0x1111_9999 & _mm512_test_epi16_mask(counts, counts);
                again = _mm512_cmpge_epu16_mask(counts, _mm512_loadu_si512(out.lanes.as_ptr() as *const _));
            }
            if BITS & REACH != 0 {
                used |= 0x0088_0000 | _pdep_u32(_mm512_test_epi64_mask(sets, sets) as u32, 0x2222_2222);
            }
            if BITS & CHECKS != 0 {
                used |= _mm512_test_epi16_mask(counts, _mm512_set1_epi64(0xFFFF << 32));
            }

            // ---- facts about men. Eight sets at a time are laid across each other, so that every
            // square gets a number of eight bits; then the squares with men move together.
            let four = |a, b, c, d| {
                let two = |a, b| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(two(a, b)), two(c, d))
            };
            let numbers = |x, y| {
                let z = or(_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y)); // both colours
                let z = _mm512_permutexvar_epi8(_mm512_load_si512(RANKS.0.as_ptr() as *const _), z);
                // Times the unit matrix: 8 x 8 bits change rows and columns.
                let z = _mm512_gf2p8affine_epi64_epi8::<0>(_mm512_set1_epi64(0x8040_2010_0804_0201u64 as i64), z);
                _mm512_maskz_compress_epi8(occ, z)
            };
            let turn_all = |x| _mm512_shuffle_epi8(x, _mm512_broadcast_i32x4(turning));
            let wide = |x| _mm512_cvtepu8_epi16(_mm512_castsi512_si256(x));
            let word = |x: usize| _mm512_set1_epi16(x as i16);
            let low_bits = |x, most: i16| _mm512_and_si512(wide(x), _mm512_set1_epi16(most));
            macro_rules! men_with {
                ($x:expr, $bit:literal) => {
                    _mm256_movepi8_mask(_mm256_slli_epi16::<{ 7 - $bit }>(_mm512_castsi512_si256($x))) as __mmask32
                };
            }
            let none = _mm_setzero_si128();

            // Attacked men: cheapest attacker as a number of two bits (pawn, minor, rook, other).
            let hit = but(own, foe3, twice(p.types[KING]));
            let low = and2(own, _mm_ternarylogic_epi64::<0x0D>(foe0, foe1, foe2)); // no pawn, but a minor or no rook
            let high = not(own, foe1);
            let push = if BITS & PUSH != 0 {
                // Where enemy pawns, which go down here, can step without being taken by a pawn.
                let full = turn(twice(occ));
                let one = not(_mm_srli_epi64::<8>(turn(swap(pawns))), full);
                let two = not(_mm_srli_epi64::<8>(and2(one, twice(RANK_6))), full);
                let to = _mm_ternarylogic_epi64::<0x54>(one, two, guarded);
                let hit = turn(steps(_mm_srli_epi64::<9>(to), _mm_srli_epi64::<7>(to)));
                not(but(own, hit, foe0), twice(p.types[PAWN] | p.types[KING]))
            } else {
                none
            };
            let a = if BITS & FINER != 0 {
                // Cheapest defender (none, pawn, minor, other), and squares that two kinds attack.
                let guard0 = and2(own, _mm_ternarylogic_epi64::<0xF4>(by0, by3, by1));
                let guard1 = but(own, by3, by0);
                let two = add_both(and2(by0, knights), or2(by0, knights), bishop);
                let two = add_both(add_both(two, by1, rook), by2, queen);
                let two = add_both(two, or2(by2, queen), king);
                numbers(four(and2(own, two), and2(own, swap(two)), guard0, guard1), four(low, high, hit, push))
            } else {
                numbers(four(and2(own, by3), low, high, none), four(none, none, hit, push))
            };
            let state = _mm512_mullo_epi16(low_bits(a, 63), word(if BITS & FINER != 0 { 640 } else { 768 }));
            let (m_hit, m_push) = (men_with!(a, 6), men_with!(a, 7));

            // Pawns, turned: squares that have a pawn ahead of them or behind.
            let fall = |x| {
                let x = _mm_srli_epi64::<8>(x);
                let x = or2(x, _mm_srli_epi64::<8>(x));
                let x = or2(x, _mm_srli_epi64::<16>(x));
                or2(x, _mm_srli_epi64::<32>(x))
            };
            let rise = |x| {
                let x = _mm_slli_epi64::<8>(x);
                let x = or2(x, _mm_slli_epi64::<8>(x));
                let x = or2(x, _mm_slli_epi64::<16>(x));
                or2(x, _mm_slli_epi64::<32>(x))
            };
            let stopped = fall(turn(swap(pawns)));
            let trouble = beside(stopped);
            let passed = only(up, stopped, trouble);
            let doubled = and2(up, fall(up));
            let level = beside(up);
            let back = or2(level, beside(rise(up)));
            let friends = or2(back, beside(fall(up)));
            let (mut form, mut m_way, mut m_dou) = (word(0), 0, 0);
            if BITS & (FORM | PAWNS | PASSER) != 0 {
                // The sets of `forms`, in their order.
                let reach = turn(foe0);
                let b = numbers(
                    turn_all(four(_mm_ternarylogic_epi64::<0xD0>(up, level, friends), but(up, back, guarded), and2(up, guarded), but(up, trouble, reach))),
                    turn_all(four(and2(up, reach), and2(up, stopped), doubled, passed)),
                );
                (m_dou, m_way) = (men_with!(b, 6), men_with!(b, 7));
                if BITS & FORM != 0 {
                    let table = |i: usize| _mm512_load_si512(FORMS.0.as_ptr().add(64 * i) as *const _);
                    form = _mm512_mullo_epi16(wide(_mm512_permutex2var_epi8(table(0), b, table(1))), word(96));
                }
            }
            // What passed pawns have ahead of them, see `way_ahead`; and men on lines to a king.
            let way = if BITS & PASSER != 0 {
                let (own, foe, hit) = (turn(own), turn(foe), turn(foe3));
                let ahead = |x| and2(passed, _mm_srli_epi64::<8>(x));
                let (enemy, friend) = (ahead(foe), ahead(own));
                let free = not(passed, fall(or3(own, foe, hit)));
                let hit = only(ahead(hit), enemy, friend);
                let far = only(passed, or3(enemy, friend, free), hit);
                [or2(friend, far), or2(hit, far), free]
            } else {
                [none; 3]
            };
            let c = numbers(turn_all(four(way[0], way[1], way[2], not(up, friends))), four(and2(alone, own), discover, none, none));
            let ahead = _mm512_slli_epi16::<7>(low_bits(c, 7));
            let (m_iso, m_pin, m_dis) = (men_with!(c, 3), men_with!(c, 4), men_with!(c, 5));
            let m_pawn = _pext_u64(p.types[PAWN], occ) as __mmask32;
            let bytes = |x: *const u8| wide(_mm512_maskz_compress_epi8(occ, _mm512_loadu_si512(x as *const _)));
            let (square, piece) = (bytes(SQUARES.0.as_ptr()), bytes(p.board.as_ptr()));
            // The attacked men come first, and an empty row if their number is odd.
            let men = m_hit.count_ones() as usize;
            let (o0, o1) = (out.row[0].as_mut_ptr(), out.row[1].as_mut_ptr());
            let mut n = 0;
            for (o, v) in [(o0, 0), (o1, 1)] {
                let table = |t: &[u16; 16]| _mm512_castsi256_si512(_mm256_load_si256(t.as_ptr() as *const _));
                let place = _mm512_xor_si512(square, word(flip[v] as usize));
                let man = _mm512_add_epi16(place, _mm512_permutexvar_epi16(piece, table(&KIND.0[v])));
                let mut i = 0;
                macro_rules! put {
                    ($m:expr, $x:expr, $first:expr) => {{
                        let m: __mmask32 = $m;
                        _mm512_storeu_si512(o.add(i) as *mut _, _mm512_maskz_compress_epi16(m, _mm512_add_epi16($x, word($first))));
                        i += m.count_ones() as usize;
                    }};
                }
                // Of pins and pawns there are never more than 16, so half a register is enough; it seldom
                // lies across two cache lines, a whole one nearly always.
                macro_rules! put_few {
                    ($m:expr, $x:expr, $first:expr) => {{
                        let m: __mmask32 = $m;
                        let rows = _mm512_maskz_compress_epi16(m, _mm512_add_epi16($x, word($first)));
                        _mm256_storeu_si256(o.add(i) as *mut _, _mm512_castsi512_si256(rows));
                        i += m.count_ones() as usize;
                    }};
                }
                let among_states = if BITS & FINER != 0 { _mm512_add_epi16(place, _mm512_permutexvar_epi16(piece, table(&KIND_5.0[v]))) } else { man };
                put!(m_hit, _mm512_add_epi16(among_states, state), 0);
                if BITS & FINER != 0 {
                    *o.add(men) = size(BITS) as u16;
                    i += men % 2;
                }
                if BITS & PINS != 0 {
                    put_few!(m_pin, man, at(BITS, PINS));
                    put_few!(m_dis, man, at(BITS, PINS) + 768);
                }
                if BITS & PUSH != 0 {
                    put!(m_push, man, at(BITS, PUSH));
                }
                let pawn = _mm512_add_epi16(place, _mm512_permutexvar_epi16(piece, table(&PAWN_KIND.0[v])));
                if BITS & PAWNS != 0 {
                    put_few!(m_way, pawn, at(BITS, PAWNS));
                    put_few!(m_iso, pawn, at(BITS, PAWNS) + 128);
                    put_few!(m_dou, pawn, at(BITS, PAWNS) + 256);
                }
                if BITS & PASSER != 0 {
                    put_few!(m_way, _mm512_add_epi16(pawn, ahead), at(BITS, PASSER));
                }
                if BITS & FORM != 0 {
                    let pawn = _mm512_add_epi16(place, _mm512_permutexvar_epi16(piece, table(&SMALL.0[v])));
                    put_few!(m_pawn, _mm512_add_epi16(pawn, form), at(BITS, FORM));
                }
                n = i;
            }

            let places: &'static Table<[[u16; 32]; 2]> = &For::<BITS>::PLACES;
            for (o, v) in [(o0, 0), (o1, 1)] {
                let rows = _mm512_add_epi16(counts, _mm512_load_si512(places.0[v].as_ptr() as *const _));
                _mm512_storeu_si512(o.add(n) as *mut _, _mm512_maskz_compress_epi16(used, rows));
            }
            n += used.count_ones() as usize;
            if again != 0 {
                for (o, v) in [(o0, 0), (o1, 1)] {
                    let rows = _mm512_add_epi16(counts, _mm512_load_si512(places.0[v].as_ptr() as *const _));
                    let rows = _mm512_add_epi16(rows, word(120));
                    _mm512_storeu_si512(o.add(n) as *mut _, _mm512_maskz_compress_epi16(again, rows));
                }
                n += again.count_ones() as usize;
            }
            out.n = n;
            out.wide = if BITS & FINER != 0 { men + men % 2 } else { 0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fast version finds the same facts as the plain one.
    #[test]
    fn fast_matches_plain() {
        fast_and_plain::<ALL>();
        fast_and_plain::<{ STATE | PAWNS | SHELTER | REACH | CHECKS | PINS | PUSH }>();
        fast_and_plain::<{ STATE | FORM | SHELTER | REACH | CHECKS | PINS | PUSH | PASSER | FINER }>();
        fast_and_plain::<{ STATE | FINER | REACH | PASSER }>();
        fast_and_plain::<{ STATE | FORM | CHECKS }>();
    }

    fn fast_and_plain<const BITS: u32>() {
        crate::attacks::init();
        let mut rng = Rng(11);
        let (mut a, mut b) = (Box::new(Rows::new()), Box::new(Rows::new()));
        let mut seen = 0;
        for f in crate::bench::FENS {
            // Second rows from all kinds of numbers on, or never.
            let second = [0; 6].map(|_| [1, 2, 3, 5, u16::MAX][rng.below(5)]);
            a.set_second(second);
            b.set_second(second);
            for _ in 0..300 {
                let mut p = Position::from_fen(f).unwrap();
                for _ in 0..80 {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    p.make(l.as_slice()[rng.below(l.n)]);
                    let flip = [[0, 7][rng.below(2)], [56, 63][rng.below(2)]];
                    let (mut ia, mut ib) = (Attacks::default(), Attacks::default());
                    collect::<BITS>(&p, flip, &mut a, &mut ia);
                    collect_plain::<BITS>(&p, flip, &mut b, &mut ib);
                    assert_eq!((a.n, a.wide, ia), (b.n, b.wide, ib), "{}", p.fen());
                    if p.checkers == 0 {
                        let (x, y) = (p.node_info(), p.node_info_known(&ia));
                        assert_eq!((x.threats, x.by_pawn, x.by_minor, x.by_rook), (y.threats, y.by_pawn, y.by_minor, y.by_rook), "{}", p.fen());
                        assert_eq!((x.chk, x.disc, x.opp_king), (y.chk, y.disc, y.opp_king), "{}", p.fen());
                    }
                    for v in 0..2 {
                        // The finer states at the front are a list of their own.
                        for x in [&mut a, &mut b] {
                            let (n, wide) = (x.n, x.wide);
                            x.row[v][..wide].sort_unstable();
                            x.row[v][wide..n].sort_unstable();
                        }
                        assert_eq!(a.row[v][..a.n], b.row[v][..b.n], "{}", p.fen());
                    }
                    seen += 1;
                }
            }
        }
        assert!(seen > 100_000, "{seen}");
    }
}
