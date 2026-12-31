//! Which relations go and come from one position to another, and how they are added, with AVX-512: contacts are found in face.rs,
//! true pairs in pairs.rs. (The same tasks for any other processor: look.rs. Who asks: kept.rs.)
//!
//! SAFETY, for all of this: the instructions are there (see the head of kept.rs), and all reads and writes stay inside whole
//! registers of whole tables, unless something else is said.

use crate::face::{self, Number, Partners};
use crate::facts;
use crate::folded;
use crate::kept::{pawns_of, Change, Pawns, Sum};
use crate::pairs;
use crate::position::Position;
use crate::rel::{Rel, Row, RELW};
use crate::types::*;
use core::arch::x86_64::*;

/// Who looks at whom, two registers: two bytes for each square with contacts, sixteen sets of squares with true pairs.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Sets(pub [[Bb; 8]; 2]);

/// The man on each square.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Men(pub [u8; 64]);

impl Sets {
    pub const EMPTY: Sets = Sets([[0; 8]; 2]);
    #[inline(always)]
    pub unsafe fn get(&self) -> [__m512i; 2] {
        [_mm512_load_si512(self.0[0].as_ptr() as *const _), _mm512_load_si512(self.0[1].as_ptr() as *const _)]
    }
    #[inline(always)]
    pub unsafe fn set(&mut self, x: [__m512i; 2]) {
        _mm512_store_si512(self.0[0].as_mut_ptr() as *mut _, x[0]);
        _mm512_store_si512(self.0[1].as_mut_ptr() as *mut _, x[1]);
    }
}

impl Men {
    pub const EMPTY: Men = Men([NO_PIECE; 64]);
    #[inline(always)]
    pub unsafe fn get(&self) -> __m512i {
        _mm512_load_si512(self.0.as_ptr() as *const _)
    }
    #[inline(always)]
    pub unsafe fn set(&mut self, x: __m512i) {
        _mm512_store_si512(self.0.as_mut_ptr() as *mut _, x);
    }
}

/// A new position.
pub struct Picture {
    sets: [__m512i; 2],
    men: __m512i,
    pawns: Pawns,
}

impl Picture {
    #[inline(always)]
    pub fn new(r: &Rel, p: &Position, hits: &facts::Sets, flip: [u8; 2]) -> Picture {
        unsafe {
            let sets = if r.pairs() { pairs::web(p) } else { face::face(p, hits) };
            Picture { sets, men: _mm512_loadu_si512(p.board.as_ptr() as *const _), pawns: pawns_of(p, flip) }
        }
    }

    #[inline(always)]
    pub fn keep(&self, sets: &mut Sets, men: &mut Men, pawns: &mut Pawns) {
        unsafe {
            sets.set(self.sets);
            men.set(self.men);
        }
        *pawns = self.pawns;
    }
}

/// Numbers of rows: 16 bits are enough for contacts, true pairs need 32.
#[derive(Default)]
pub struct Changes {
    short: Change<u16>,
    long: Change<u32>,
}

/// See `face::Partners`.
pub struct Tables(Partners);

impl Tables {
    pub fn new(pairs: bool, pawns: Option<u32>, none: u32, partner: &[[u16; 96]]) -> Tables {
        // The first row of the pawn pairs does not fit into 16 bits with true pairs, `face::pawn_pairs` adds it there.
        Tables(if pairs { Partners::new(0, 0, partner) } else { Partners::new(pawns.unwrap_or(0) as u16, none as u16, partner) })
    }
}

/// Which of eight neighbouring plies is most like the new position. None if the best one was seen another way round.
#[inline(always)]
pub fn nearest(r: &Rel, new: &Picture, sets: &[Sets], pawns: &[Pawns]) -> Option<usize> {
    assert!(sets.len() == 8 && pawns.len() == 8);
    unsafe {
        if r.pairs() {
            pairs::nearest(new.sets, new.pawns, sets.as_ptr(), pawns.as_ptr())
        } else {
            face::nearest(new.sets, new.pawns, sets.as_ptr(), pawns.as_ptr())
        }
    }
}

/// The rows that go and come from an old position (who looks at whom, who stands where, the pawns) to the new one.
#[inline(always)]
pub fn changes(r: &Rel, (sets, men, pawns): (&Sets, &Men, Pawns), new: &Picture, flip: [u8; 2], out: &mut Changes) {
    let none = r.rows().len() as u32 - 1;
    unsafe {
        if r.pairs() {
            pairs::changes(none, (sets.get(), men.get()), (new.sets, new.men), flip, &mut out.long);
            if pawns != new.pawns {
                face::pawn_pairs(&r.tables.0, folded::ROWS as u32, &r.partner, none, pawns, new.pawns, flip, &mut out.long);
            }
        } else {
            face::contacts(r.contact, none as u16, sets.get(), new.sets, flip, &mut out.short);
            if let Some(first) = r.pawns.filter(|_| pawns != new.pawns) {
                face::pawn_pairs(&r.tables.0, first, &r.partner, none, pawns, new.pawns, flip, &mut out.short);
            }
        }
    }
}

/// Asks for all rows of both views at once, into the second cache; into the first one brings nothing more.
#[inline(always)]
pub fn fetch(r: &Rel, c: &Changes) {
    if r.pairs() { fetch_all(&c.long, r.rows()) } else { fetch_all(&c.short, r.rows()) }
}

#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn fetch_all<T: Number>(c: &Change<T>, r: &[Row]) {
    // One loop: behind the shorter list are empty rows.
    for i in 0..c.come.n.max(c.go.n) {
        for x in [c.come.row[0][i], c.come.row[1][i], c.go.row[0][i], c.go.row[1][i]] {
            for line in 0..RELW / 64 {
                // SAFETY: asking for a wrong address would do no harm.
                unsafe { _mm_prefetch::<_MM_HINT_T1>((r.as_ptr().wrapping_add(x.at()) as *const i8).wrapping_add(64 * line)) };
            }
        }
    }
}

/// Writes the sums of `from`, with the rows that go and come for view v, to both places.
#[inline(always)]
pub unsafe fn add(r: &Rel, from: *const Sum, to: [*mut Sum; 2], c: &mut Changes, v: usize) {
    if r.pairs() { add_signed(from, to, r.rows(), &mut c.long, v) } else { add_small(from, to, r.rows(), &mut c.short, v) }
}

/// So many sums at a time: 16 registers.
const PART: usize = if RELW < 512 { RELW } else { 512 };
const REGS: usize = PART / 32;

/// Weights of any size. They are stored 128 higher, and as every row that comes has one that goes beside it (an empty one if need
/// be), the 128 cancel out.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline)]
unsafe fn add_signed(from: *const Sum, to: [*mut Sum; 2], r: &[Row], c: &mut Change<u32>, v: usize) {
    let empty = r.len() as u32 - 1;
    let n = c.come.n.max(c.go.n);
    for list in [&mut c.come, &mut c.go] {
        if list.full < n {
            list.row[v][list.n..n].fill(empty);
        }
    }
    let (come, go) = (&c.come.row[v][..n], &c.go.row[v][..n]);
    let signs = _mm512_set1_epi16(0xFF01u16 as i16);
    for at in (0..RELW).step_by(PART) {
        let mut s = [_mm512_setzero_si512(); REGS];
        for k in 0..REGS {
            s[k] = _mm512_load_si512((from as *const i16).add(at + 32 * k) as *const _);
        }
        for (&x, &y) in come.iter().zip(go) {
            let row = |x: u32, k: usize| _mm512_load_si512((r.as_ptr().add(x as usize) as *const u8).add(at + 64 * k) as *const _);
            for k in 0..REGS / 2 {
                let (x, y) = (row(x, k), row(y, k));
                s[2 * k] = _mm512_add_epi16(s[2 * k], _mm512_maddubs_epi16(_mm512_unpacklo_epi8(x, y), signs));
                s[2 * k + 1] = _mm512_add_epi16(s[2 * k + 1], _mm512_maddubs_epi16(_mm512_unpackhi_epi8(x, y), signs));
            }
        }
        for t in &to[..if to[0] == to[1] { 1 } else { 2 }] {
            for k in 0..REGS {
                _mm512_store_si512((*t as *mut i16).add(at + 32 * k) as *mut _, s[k]);
            }
        }
    }
}

/// Weights of at most 63, as contacts have: one row that comes less one that goes fits into a byte, and two such differences are
/// added with one instruction.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline)]
unsafe fn add_small(from: *const Sum, to: [*mut Sum; 2], r: &[Row], c: &mut Change<u16>, v: usize) {
    // Both lists get empty rows until they are equally long, and an even number.
    let empty = r.len() as u16 - 1;
    let n = (c.come.n.max(c.go.n) + 1) & !1;
    for list in [&mut c.come, &mut c.go] {
        if list.full < n {
            list.row[v][list.n..n].fill(empty);
        }
    }
    let (come, go) = (&c.come.row[v][..n], &c.go.row[v][..n]);
    let ones = _mm512_set1_epi8(1);
    for at in (0..RELW).step_by(PART) {
        let mut s = [_mm512_setzero_si512(); REGS];
        for k in 0..REGS {
            s[k] = _mm512_load_si512((from as *const i16).add(at + 32 * k) as *const _);
        }
        let row = |f: u16| (r.as_ptr().add(f as usize) as *const u8).add(at);
        let get = |p: *const u8, k: usize| _mm512_load_si512(p.add(64 * k) as *const _);
        for (a, b) in come.chunks_exact(2).zip(go.chunks_exact(2)) {
            let (a, b) = ([row(a[0]), row(a[1])], [row(b[0]), row(b[1])]);
            for k in 0..REGS / 2 {
                let x = _mm512_sub_epi8(get(a[0], k), get(b[0], k));
                let y = _mm512_sub_epi8(get(a[1], k), get(b[1], k));
                s[2 * k] = _mm512_add_epi16(s[2 * k], _mm512_maddubs_epi16(ones, _mm512_unpacklo_epi8(x, y)));
                s[2 * k + 1] = _mm512_add_epi16(s[2 * k + 1], _mm512_maddubs_epi16(ones, _mm512_unpackhi_epi8(x, y)));
            }
        }
        for t in &to[..if to[0] == to[1] { 1 } else { 2 }] {
            for k in 0..REGS {
                _mm512_store_si512((*t as *mut i16).add(at + 32 * k) as *mut _, s[k]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look;
    use crate::nnue::L1;
    use crate::rel::{self, CONTACT, PAIRS, PPAIR, SQUARES};

    /// The same rows go and come as look.rs finds: from move to move, and between positions that have nothing to do with each other.
    #[test]
    fn same_rows_as_without_avx512() {
        if RELW == 0 {
            return;
        }
        crate::attacks::init();
        let mut rng = Rng(5);
        let places: Vec<usize> = (0..L1).collect();
        for families in [[(PAIRS, 20 * SQUARES), (PPAIR, 2304)], [(CONTACT, 9216), (PPAIR, 2304)]] {
            let mut file = [&b"BOJEREL1"[..], &(L1 as u32).to_le_bytes(), &2u32.to_le_bytes()].concat();
            families.iter().for_each(|&(bit, rows)| file.extend([bit.to_le_bytes(), (rows as u32).to_le_bytes()].concat()));
            file.resize(file.len() + families.iter().map(|x| x.1).sum::<usize>() * L1, 0);
            let r = rel::load(&file, &places).unwrap().unwrap();
            let (mut wide, mut any) = (Changes::default(), look::Changes::default());
            let (mut old, mut other) = ((Sets::EMPTY, Men::EMPTY, [0; 2]), (look::Sets::EMPTY, look::Men::EMPTY, [0; 2]));
            let (mut compared, mut most) = (0, 0);
            for round in 0..600 {
                let mut p = Position::from_fen(crate::bench::FENS[rng.below(crate::bench::FENS.len())]).unwrap();
                for _ in 0..rng.below(100) {
                    let l = p.legal_moves();
                    if l.n == 0 {
                        break;
                    }
                    p.make(l.as_slice()[rng.below(l.n)]);
                    if round % 4 > 0 && rng.below(3) > 0 {
                        continue;
                    }
                    let flip = [[0, 7][rng.below(2)], [56, 63][rng.below(2)]];
                    let mut known = crate::facts::Attacks::default();
                    crate::facts::collect_plain::<{ crate::facts::STATE }>(&p, flip, &mut crate::facts::Rows::new(), &mut known);
                    let (a, b) = (Picture::new(&r, &p, &known.sets, flip), look::Picture::new(&r, &p, &known.sets, flip));
                    changes(&r, (&old.0, &old.1, old.2), &a, flip, &mut wide);
                    look::changes(&r, (&other.0, &other.1, other.2), &b, flip, &mut any);
                    a.keep(&mut old.0, &mut old.1, &mut old.2);
                    b.keep(&mut other.0, &mut other.1, &mut other.2);
                    let (short, long) = (&wide.short, &wide.long);
                    for (from, to) in [([&short.go, &short.come], [&long.go, &long.come])].iter().flat_map(|(s, l)| [(s[0], l[0]), (s[1], l[1])]).zip([&any.go, &any.come]) {
                        let all = |n: usize, row: &dyn Fn(usize) -> [u32; 2]| {
                            let mut x: Vec<_> = (0..n).map(row).collect();
                            x.sort();
                            x
                        };
                        let got = if r.pairs() { all(from.1.n, &|i| [from.1.row[0][i], from.1.row[1][i]]) } else { all(from.0.n, &|i| [from.0.row[0][i] as u32, from.0.row[1][i] as u32]) };
                        assert_eq!(got, all(to.n, &|i| [to.row[0][i], to.row[1][i]]), "{}", p.fen());
                        most = most.max(to.n);
                    }
                    compared += 1;
                }
            }
            assert!(compared > 10_000 && most > 32, "{compared} {most}");
        }
    }
}
