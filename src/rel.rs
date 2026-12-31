//! Relations between the men: rows of weights, not for "a knight on f3" but for "the knight on f3 is protected by a pawn", which the
//! last `RELW` neurons see (docs/RELATIONS.md). Here they are read, and `Rel::each` finds those that hold in a position, man by man:
//! slow, and right by simplicity. It is the control for the tests and for BOJE_ANEW=1. The fast way is kept.rs.
//!
//! Whose idea: that neurons see who attacks and protects whom is public, "threat inputs" (Stockfish since version 18, PlentyChess 8). True
//! pairs are the same kind of input, and Stockfish 19 has inputs for pairs of pawns too. Contacts, and relations for a part of the
//! neurons only, were thought of here; the code was written without that of another engine.

use crate::attacks::{pawn_set_attacks, piece_attacks};
use crate::folded;
use crate::kept::finder::Tables;
use crate::nnue::{env_or, in_sums, L1};
use crate::position::Position;
use crate::shared;
use crate::types::*;

/// So many of the last neurons see relations: as many as the network needs that is built in (build.rs), if BOJE_RELW does not say
/// otherwise. 0: this program knows no relations and pays nothing for them.
pub const RELW: usize = env_or(option_env!("BOJE_RELW"), 0);
// Parts of 512 sums, or one smaller part.
const _: () = assert!(RELW <= L1 && RELW % 64 == 0 && (RELW % 512 == 0 || 512 % RELW == 0));

/// The families, by their bits in the file: a man looks at another one, by kind and square of both; a man of some kind looks at the
/// man there; king and pawn (known, but not built in); two pawns on one file or on neighbouring ones.
pub const PAIRS: u32 = 1;
pub const CONTACT: u32 = 2;
pub const KPAWN: u32 = 1 << 30;
pub const PPAIR: u32 = 1 << 31;
/// So many different (kind of man, from, to) there are on an empty board; pawns that go down are a kind of their own.
pub const SQUARES: usize = 3864;

/// The weights of a row for the last neurons, all 128 higher: one that comes and one that goes are added in one step, and the 128
/// cancels (look.rs, wide.rs).
#[derive(Clone, Copy, PartialEq)]
#[repr(C, align(64))]
pub struct Row(pub [u8; RELW]);
pub const EMPTY: Row = Row([128; RELW]);

pub struct Rel {
    /// (bit, first row) of the families in the file.
    first: Vec<(u32, usize)>,
    /// The rows in the order of the file, behind them an empty one. For true pairs only `each` needs them.
    file: Vec<Row>,
    /// True pairs: the rows in the order of folded.rs, perhaps shared with other programs (shared.rs), and what `about` says of that.
    folded: &'static [Row],
    common: &'static str,
    /// Number of (kind, from, to) among `SQUARES`, see `pair_table`.
    table: Vec<u16>,
    /// The first row of the contacts, of the pawn pairs in `rows`.
    pub contact: Option<u32>,
    pub pawns: Option<u32>,
    /// Pawn pairs: the row for two pawns by their numbers among 96 (colour in the view, square), without the first row.
    pub partner: Vec<[u16; 96]>,
    /// What else the finder wants to know.
    pub tables: Tables,
    /// Length of this part of the file.
    pub bytes: usize,
    /// So many of the last neurons see relations in this network; 0: rows without weight.
    pub cells: usize,
}

/// Reads what may stand behind an ordinary network: "BOJEREL1", L1, number of families, (bit, rows) of each, then the rows in the
/// order of the file. "BOJEREL2" says before the rows how many of the last neurons they have weights for, and leaves out the zeros of the
/// others: half of the file if half of the neurons see relations. `place`: where each neuron of the file is among the inputs of the second layer (`nnue::places`); the rows are
/// kept in that order, because two of them are interleaved when they are added.
pub fn load(b: &[u8], place: &[usize]) -> Result<Option<Box<Rel>>, String> {
    let short = b.starts_with(b"BOJEREL2");
    if b.len() < 16 || !short && !b.starts_with(b"BOJEREL1") {
        return Ok(None);
    }
    if RELW == 0 {
        return Err("the network has relations between the men, and this program was built without them (build it with this network, or with BOJE_RELW)".into());
    }
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    if u(8) as usize != L1 {
        return Err("relations for another width".into());
    }
    let (mut first, mut n) = (Vec::<(u32, usize)>::new(), 0);
    let families = u(12) as usize;
    if families == 0 || families > 4 || b.len() < 16 + 8 * families + if short { 4 } else { 0 } {
        return Err(format!("the relations are cut off, or there are {families} families of them"));
    }
    for i in 0..families {
        let (bit, rows) = (u(16 + 8 * i), u(20 + 8 * i) as usize);
        if ![(PAIRS, 20 * SQUARES), (CONTACT, 9216), (KPAWN, 9216), (PPAIR, folded::PAWN_PAIRS)].contains(&(bit, rows)) {
            return Err(format!("unknown relations {bit} with {rows} rows"));
        }
        // Only `each` could find these; the fast way would leave them out without a word.
        if bit == KPAWN {
            return Err("relations between a king and the pawns: this program does not keep them up to date".into());
        }
        // The second list of a kind would never be read, and contacts are numbered with 16 bits, which pairs do not fit into.
        if first.iter().any(|f| f.0 == bit || f.0 | bit == PAIRS | CONTACT) {
            return Err("two families of relations that do not go together: contact and pairs, or one of them twice".into());
        }
        first.push((bit, n));
        n += rows;
    }
    let (head, width) = if short { (20 + 8 * families, u(16 + 8 * families) as usize) } else { (16 + 8 * families, L1) };
    if width == 0 || width > L1 {
        return Err(format!("relations for {width} of {L1} cells"));
    }
    let Some(rows) = b.get(head..head + n * width) else { return Err("the relations are cut off".into()) };
    // The first neuron that sees relations; those before `without` have no weights in the file.
    let without = L1 - width;
    let low = without + rows.chunks_exact(width).fold(width, |low, r| r[..low].iter().position(|&x| x != 0).unwrap_or(low));
    if low < L1 - RELW {
        return Err(format!("cell {low} of {L1} sees relations, but this program has rows for the last {RELW} only (BOJE_RELW when it was built)"));
    }
    if rows.iter().fold(0, |m, &x| m.max((x as i8).unsigned_abs())) > 63 {
        return Err("relations with weights above 63: two of them would not fit into a byte".into());
    }
    // The neuron of the file for each place.
    let mut from = vec![0; L1];
    place.iter().enumerate().for_each(|(j, &p)| from[p] = j);
    let stored = |r: &[u8]| {
        let mut row = EMPTY;
        row.0.iter_mut().zip(&from[L1 - RELW..]).filter(|(_, &j)| j >= without).for_each(|(x, &j)| *x = r[j - without] ^ 128);
        row
    };
    let file: Vec<Row> = rows.chunks_exact(width).map(stored).chain([EMPTY]).collect();
    let at = |bit: u32| first.iter().find(|f| f.0 == bit).map(|f| f.1);
    let (table, partner) = (pair_table(), partners());
    let (folded, common): (&'static [Row], &'static str) = at(PAIRS).map_or((&[] as &'static [Row], shared::OWN), |pairs| {
        let number = |c: usize, kind: usize, from: usize, d: usize, target: usize, to: usize| pairs + pair(&table, c, kind, from, d, target, to);
        // What the rows are made from: those of the file, as this program stores them, and where the families begin.
        let mut sum = shared::Sum::new();
        // SAFETY: rows are plain bytes.
        sum.add(unsafe { std::slice::from_raw_parts(file.as_ptr() as *const u8, std::mem::size_of_val(&file[..])) });
        first.iter().for_each(|&(bit, at)| sum.add(&((at as u64) << 32 | bit as u64).to_le_bytes()));
        shared::table(sum.end(), folded::ROWS + folded::PAWN_PAIRS + 1, || folded::rows(&file, &number, at(PPAIR), &partner))
    });
    let contact = at(CONTACT).map(|x| x as u32);
    let pawns = if folded.is_empty() { at(PPAIR) } else { Some(folded::ROWS) }.map(|x| x as u32);
    let none = if folded.is_empty() { n } else { folded.len() - 1 };
    Ok(Some(Box::new(Rel {
        tables: Tables::new(!folded.is_empty(), pawns, none as u32, &partner),
        first,
        file,
        folded,
        common,
        table,
        contact,
        pawns,
        partner,
        bytes: head + n * width,
        cells: (L1 - low).next_multiple_of(64),
    })))
}

impl Rel {
    /// Has this network true pairs? Otherwise it has contacts, or only pawn pairs.
    #[inline(always)]
    pub fn pairs(&self) -> bool {
        !self.folded.is_empty()
    }

    /// The rows that the finders give the numbers of; the last one is empty.
    #[inline(always)]
    pub fn rows(&self) -> &[Row] {
        if self.pairs() { self.folded } else { &self.file }
    }

    /// Drops what only `each` needs: 40 to 80 megabytes with true pairs.
    pub fn without_control(&mut self) {
        if self.pairs() {
            self.file = Vec::new();
        }
    }

    /// What a user should know: a program with longer rows than its network needs plays the same moves, but slowly.
    pub fn about(&self) -> String {
        let kind = if self.pairs() { "true pairs" } else if self.contact.is_some() { "contacts" } else { "pawn pairs only" };
        let slow = if self.cells > 0 && self.cells <= RELW / 2 { " (build the program with this network: it would be faster)" } else { "" };
        format!("relations: {kind}, seen by the last {} of {L1} cells, rows for {RELW}{slow}{}", self.cells, self.common)
    }

    /// Adds the rows of all relations that hold to the sums of both views (`flip` turns a square into the view of that side).
    pub fn add(&self, p: &Position, flip: [u8; 2], sums: &mut [[i16; L1]; 2]) {
        self.each(p, flip, |side, r| {
            for (k, &x) in self.file[r].0.iter().enumerate() {
                let a = &mut sums[side][in_sums(L1 - RELW + k)];
                *a = a.wrapping_add(x as i16 - 128);
            }
        });
    }

    /// Calls `f` with the view and the row, in the order of the file, for every relation that holds.
    pub fn each(&self, p: &Position, flip: [u8; 2], mut f: impl FnMut(usize, usize)) {
        let occ = p.occ();
        let (mut men, mut hits) = (Vec::with_capacity(32), [[0u64; 6]; 2]);
        let mut left = occ;
        while left != 0 {
            let sq = pop(&mut left);
            let (c, k) = man(p, sq);
            let look = if k == PAWN { pawn_set_attacks(c, bit(sq)) } else { piece_attacks(k, sq, occ) };
            hits[c][k] |= look;
            men.push((sq, c, k, look & occ));
        }
        for side in 0..2 {
            let view = |sq: usize| sq ^ flip[side] as usize;
            for &(family, first) in &self.first {
                match family {
                    CONTACT => {
                        for &(sq, c, k, _) in &men {
                            let row = first + (((c ^ side) * 6 + k) * 64 + view(sq)) * 12;
                            for by in 0..2 {
                                for kind in (0..6).filter(|&kind| has(hits[by][kind], sq)) {
                                    f(side, row + (by ^ side) * 6 + kind);
                                }
                            }
                        }
                    }
                    PAIRS => {
                        for &(from, c, k, look) in &men {
                            let mut left = look & !p.types[KING];
                            while left != 0 {
                                let to = pop(&mut left);
                                let (d, target) = man(p, to);
                                f(side, first + pair(&self.table, c ^ side, k, view(from), d ^ side, target, view(to)));
                            }
                        }
                    }
                    _ => {
                        let pawns = || men.iter().filter(|m| m.2 == PAWN);
                        for &(sq, c, ..) in pawns() {
                            let (me, a) = ((c ^ side) * 48 + view(sq) - 8, view(sq));
                            for &(other, d, ..) in pawns().filter(|m| m.0 != sq) {
                                // The first of two is the one with the lower file, or the lower rank on the same file.
                                let b = view(other);
                                let next = b % 8 == a % 8 + 1;
                                if next || b % 8 == a % 8 && b > a {
                                    f(side, first + me * 24 + if next { 12 } else { 0 } + (d ^ side) * 6 + b / 8 - 1);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Colour and kind of the man on a square.
fn man(p: &Position, sq: usize) -> (usize, usize) {
    ((p.board[sq] >> 3) as usize, (p.board[sq] & 7) as usize)
}

/// Number of a true pair as one side sees it: colour (own 0, foe 1), kind and square of the looker, then of the man he looks at.
fn pair(table: &[u16], c: usize, kind: usize, from: usize, d: usize, target: usize, to: usize) -> usize {
    let kind = if kind == PAWN && c == 1 { 6 } else { kind };
    ((c * 2 + d) * 5 + target) * SQUARES + table[(kind * 64 + from) * 64 + to] as usize
}

/// Number of a pair of squares (kind of looker, from, to) as in the trainer; 6 is a pawn that moves down.
fn pair_table() -> Vec<u16> {
    let mut table = vec![u16::MAX; 7 * 64 * 64];
    let mut n = 0;
    for kind in 0..7 {
        for from in 0..64 {
            let mut hit = match kind {
                PAWN => pawn_set_attacks(WHITE, bit(from)),
                6 => pawn_set_attacks(BLACK, bit(from)),
                _ => piece_attacks(kind, from, 0),
            };
            while hit != 0 {
                table[(kind * 64 + from) * 64 + pop(&mut hit)] = n;
                n += 1;
            }
        }
    }
    assert_eq!(n as usize, SQUARES);
    table
}

/// See `Rel::partner`: the first of two pawns, by file and then rank, has the row, the second one its colour and rank.
fn partners() -> Vec<[u16; 96]> {
    let place = |x: usize| (x % 48 % 8, x % 48 / 8);
    let row = |a: usize, b: usize| {
        let (one, two) = if place(a) < place(b) { (a, b) } else { (b, a) };
        (one * 24 + (place(a).0 != place(b).0) as usize * 12 + two / 48 * 6 + two % 48 / 8) as u16
    };
    (0..96).map(|a| std::array::from_fn(|b| row(a, b))).collect()
}
