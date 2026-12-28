//! Efficiently updatable network: (768 mirrored inputs -> L1) x 2 with squared
//! clipped ReLU, and behind it, chosen by the number of pieces,
//!
//! * one output neuron (file format 2 in docs/FORMATS.md), or
//! * a second layer of L2 neurons and an output (format 3 there).
//!
//! In format 3 the last SW neurons of each side also know which men are attacked,
//! by what, and whether they are defended. Few men are attacked at a time, so
//! their part of the sum is not kept up to date but added up for each evaluation.
//! With facts (facts.rs) the same neurons also learn about free squares, attacks
//! around the kings, checks, pins and pawns.

use crate::facts::{self, Attacks, Rows};
use crate::position::Position;
use crate::threats::{attacked, Attacked};
use crate::types::*;
use crate::util::zeroed_box;

/// The sizes come from the head of the network file (see build.rs). For experiments they can be
/// overridden at build time, for example `BOJE_L1=256 BOJE_NET=/path/net.bjnn cargo build --release`.
pub const L1: usize = env_or(option_env!("BOJE_L1"), 256);
pub const KING_BUCKETS: usize = env_or(option_env!("BOJE_KB"), 1);
/// Sets of last layers: 8 by the number of men, or 32 = these 8 times 4 kinds of position (`output_bucket`).
pub const OUT_BUCKETS: usize = env_or(option_env!("BOJE_SETS"), 8);
const _: () = assert!(OUT_BUCKETS == 8 || OUT_BUCKETS == 32 && L2 > 0);
/// Neurons of the second layer; 0 means a network of format 2.
pub const L2: usize = env_or(option_env!("BOJE_L2"), 0);
/// How many of the 16 rotations of a block of 64 inputs the second layer uses.
pub const KEEP: usize = match env_or(option_env!("BOJE_KEEP"), 0) {
    0 => 16,
    k => k,
};
const DEEP: bool = L2 > 0;
/// Neurons of a third layer, which reads the 32 numbers behind the second one; both feed the output.
pub const L3: usize = env_or(option_env!("BOJE_L3"), 0);
const _: () = assert!(L3 == 0 || L3 % 32 == 0 && L2 == 16);
/// How many neurons (the last ones) know the state of attacked men.
pub const SW: usize = env_or(option_env!("BOJE_SW"), 0);
/// More facts for the same neurons (bits, see facts.rs); 0 = only the attacked men.
pub const FACTS: u32 = env_or(option_env!("BOJE_FACTS"), 0) as u32;
/// Rows for those neurons.
const LAST_ROWS: usize = if SW > 0 { facts::size(FACTS | facts::STATE) } else { 0 };
const _: () = assert!(FACTS == 0 || SW > 0 && FACTS & !facts::ALL == 0 && FACTS & facts::STATE == 0);
// Row numbers have 16 bits.
const _: () = assert!(LAST_ROWS < 1 << 16);
const _: () = assert!(L2 == 0 || L2 == 16 && L1 % 64 == 0 && KEEP <= 16);
const _: () = assert!(SW % 64 == 0 && SW <= L1 && (SW == 0 || DEEP));
/// Blocks of 64 inputs of the second layer.
const BLOCKS: usize = if DEEP { 2 * L1 / 64 } else { 0 };
/// Scale of the accumulators.
const QA: i32 = if DEEP { 255 } else { 1020 };
const QB: i32 = 1024;
const SCALE: i32 = 400;
/// 65025 / 2 * QB / SCALE, see "Format 2" in docs/FORMATS.md.
const DIV: i32 = 83232;

const fn env_or(v: Option<&str>, default: usize) -> usize {
    match v {
        None => default,
        Some(s) => {
            let b = s.as_bytes();
            let (mut n, mut i) = (0, 0);
            while i < b.len() {
                n = n * 10 + (b[i] - b'0') as usize;
                i += 1;
            }
            n
        }
    }
}

/// Feature weights are 16-bit numbers in format 2 and bytes in format 3.
pub struct Choose<const BYTES: bool>;
pub trait Weight {
    type T: Copy + Into<i16> + 'static;
}
impl Weight for Choose<false> {
    type T = i16;
}
impl Weight for Choose<true> {
    type T = i8;
}
type FtRow = [<Choose<DEEP> as Weight>::T; L1];

#[repr(C, align(64))]
pub struct Net {
    ft_w: [FtRow; KING_BUCKETS * 768],
    ft_b: [i16; L1],
    out_w: [[i16; 2 * L1]; if DEEP { 0 } else { OUT_BUCKETS }],
    out_b: [i32; OUT_BUCKETS],
    /// What an attacked man adds to the last SW neurons, by state and feature; then
    /// the rows of the other facts. One more row stays zero.
    state_w: [StateRow; LAST_ROWS + 1],
    stacks: [Stack; if DEEP { OUT_BUCKETS } else { 0 }],
    bucket: [u8; 64],
    /// No weight in `state_w` behind the finer states is larger than 63, so two rows can be
    /// added as bytes.
    small: bool,
    /// By kind of man: from this number of squares near a king on, a number has a second row (`Rows::set_second`).
    second: [u16; 6],
}

/// For SW = 64 exactly one cache line.
#[repr(C, align(64))]
struct StateRow([i8; SW]);

/// The layers behind the accumulators for one output bucket.
///
/// The inputs come in blocks of 64 bytes, 16 groups of four. `w2[block * KEEP + r]`
/// connects group g with output (g + 16 - r) % 16: one instruction multiplies and
/// adds all of them, into a register of its own for each r. When all blocks are
/// done, these registers are rotated by r lanes, so that the outputs meet.
#[repr(C, align(64))]
struct Stack {
    w2: [[i8; 64]; BLOCKS * KEEP],
    s2: [f32; 16],
    b2: [f32; 16],
    /// For clamp(y, 0, 1) and for min(y * y, 1).
    w4: [[f32; 16]; 2],
    b4: f32,
    third: [Third; L3 / 32],
}

/// The third layer: z = b + w * (clamp(y, 0, 1), min(y * y, 1)), clamped to 0 .. 1 and weighted with `out`.
#[repr(C, align(64))]
struct Third {
    /// By input, then by neuron.
    w: [[f32; 32]; 32],
    b: [f32; 32],
    out: [f32; 32],
}

/// Packing two registers of 16-bit numbers into bytes interleaves them in units
/// of 8. So the neurons are stored in an order that this turns into the right one:
/// unit u of every 64 neurons in memory is unit UNITS[u] of the file.
#[cfg(target_feature = "avx512bw")]
const UNITS: [usize; 8] = if DEEP { [0, 2, 4, 6, 1, 3, 5, 7] } else { [0, 1, 2, 3, 4, 5, 6, 7] };
#[cfg(not(target_feature = "avx512bw"))]
const UNITS: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Where neuron j of the file is stored.
const fn stored(j: usize) -> usize {
    let mut u = 0;
    while UNITS[u] != j / 8 % 8 {
        u += 1;
    }
    j / 64 * 64 + u * 8 + j % 8
}

static mut NET: *const Net = std::ptr::null();
static EMBEDDED: &[u8] = include_bytes!(env!("BOJE_NET_FILE"));

/// The network that new searchers start with, if there is one.
pub fn default_net() -> Option<&'static Net> {
    unsafe { NET.as_ref() }
}

pub fn set_default(n: &'static Net) {
    unsafe { NET = n };
}

/// Loads the network named by the environment variable BOJE_EVAL, or else the
/// embedded one.
pub fn init() {
    if default_net().is_some() {
        return;
    }
    let r = match std::env::var("BOJE_EVAL") {
        Ok(f) if !f.is_empty() => load_file(&f),
        _ if EMBEDDED.is_empty() => return,
        _ => load_bytes(EMBEDDED),
    };
    match r {
        Ok(n) => set_default(n),
        Err(e) => eprintln!("info string network not usable: {e}"),
    }
}

impl Net {
    /// For each king and each kind of enemy man exactly one of ten rows is true: how many squares near the king such men attack.
    /// Mostly it is the row for 0. So this one moves into the bias of the last neurons and is taken away from the nine others:
    /// the sums stay the same, and nothing has to be added for 0. What does not fit into a byte any more (or into the 63 that
    /// rows added in fours may have) goes into a second row of the number, 120 rows further on.
    fn nothing_near(&mut self) {
        let most = if self.small { 63 } else { 127 };
        let first = facts::at(FACTS | facts::STATE, facts::SHELTER);
        self.second = [u16::MAX; 6];
        for k in 0..12 {
            let none = std::mem::replace(&mut self.state_w[first + 10 * k].0, [0; SW]);
            for (j, &x) in none.iter().enumerate() {
                let b = &mut self.ft_b[L1 - SW + stored(j)];
                *b = b.wrapping_add(x as i16);
            }
            for number in (1..10).rev() {
                let r = first + 10 * k + number;
                for (j, &x) in none.iter().enumerate() {
                    let d = self.state_w[r].0[j] as i32 - x as i32;
                    let part = d.clamp(-most, most);
                    self.state_w[r].0[j] = part as i8;
                    self.state_w[r + 120].0[j] = (d - part) as i8;
                    if d != part {
                        self.second[k % 6] = self.second[k % 6].min(number as u16);
                    }
                }
            }
        }
    }
}

pub fn load_file(path: &str) -> Result<&'static Net, String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    load_bytes(&b)
}

/// Networks live until the program ends; a handful of loads costs little.
pub fn load_bytes(b: &[u8]) -> Result<&'static Net, String> {
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let version = if DEEP { 3 } else { 2 };
    if b.len() < 128 || &b[..8] != if DEEP { b"BOJENET3" } else { b"BOJENET2" } {
        return Err(format!("not a BOJENET{version} file"));
    }
    if (u(8), u(12), u(16)) != (L1, KING_BUCKETS, OUT_BUCKETS) {
        return Err(format!(
            "network is {}x{}x{}, this build needs {L1}x{KING_BUCKETS}x{OUT_BUCKETS}",
            u(8),
            u(12),
            u(16)
        ));
    }
    let scales = if DEEP { (QA, 254, SCALE) } else { (QA, QB, SCALE) };
    if (u(24) as i32, u(28) as i32, u(32) as i32) != scales {
        return Err("unexpected quantisation constants".into());
    }
    // Kind of rows for the last neurons: 4 is attacked men only, 16 more facts too,
    // named by the bits at 120. A network may lack some of the facts of this build.
    let kind = if SW > 0 { b[113] } else { 0 };
    let given = if DEEP && kind == 16 { u(120) as u32 } else { 0 };
    if given & !FACTS != 0 {
        return Err(format!("the network needs facts ({given}) that this build does not have ({FACTS})"));
    }
    if SW > 0 && kind != 4 && (kind != 16 || given == 0) {
        return Err(format!("unknown kind of inputs ({kind})"));
    }
    // l2, l3, and the kinds of activation, inputs and buckets that are built in.
    if DEEP && ((u(100), u(104)) != (L2, L3) || L3 > 0 && b[111] != 1 || b[108..115] != [0, 1, 2, b[111], 1, kind, 0] || b[115] as usize % 16 != KEEP % 16 || u(116) % L1 != SW % L1) {
        return Err(format!("the layers behind the accumulators do not fit this build ({L2} wide, {KEEP} rotations, {SW} neurons with states)"));
    }
    let behind = if DEEP { OUT_BUCKETS * (L2 * 2 * L1 + 4 * (4 * L2 + 1 + L3 * (2 * L2 + 2))) } else { OUT_BUCKETS * (4 * L1 + 4) };
    let need = 128 + std::mem::size_of::<FtRow>() * KING_BUCKETS * 768 + 2 * L1 + (if SW > 0 { facts::in_file(given | facts::STATE) } else { 0 }) * SW + behind;
    if b.len() < need {
        return Err(format!("file has {} bytes, need {need}", b.len()));
    }
    let mut n: Box<Net> = zeroed_box();
    n.bucket.copy_from_slice(&b[36..100]);
    if n.bucket.iter().any(|&x| x as usize >= KING_BUCKETS) {
        return Err("king bucket map out of range".into());
    }
    let mut o = 128;
    let mut take = |bytes: usize| {
        o += bytes;
        &b[o - bytes..o]
    };
    for r in n.ft_w.iter_mut() {
        // SAFETY: the bytes cover exactly this row, and any value is a valid weight.
        let to = unsafe { std::slice::from_raw_parts_mut(r.as_mut_ptr() as *mut u8, std::mem::size_of::<FtRow>()) };
        let size = to.len() / L1;
        for (j, x) in take(to.len()).chunks_exact(size).enumerate() {
            to[stored(j) * size..][..size].copy_from_slice(x);
        }
    }
    let mut i16s = |dst: &mut [i16], place: fn(usize) -> usize| {
        for (j, x) in take(2 * dst.len()).chunks_exact(2).enumerate() {
            dst[place(j)] = i16::from_le_bytes([x[0], x[1]]);
        }
    };
    i16s(&mut n.ft_b, stored);
    for r in n.out_w.iter_mut() {
        i16s(r, |j| j);
    }
    if SW > 0 {
        let rows: Vec<&[u8]> = (0..facts::in_file(given | facts::STATE)).map(|_| take(SW)).collect();
        for (r, parts) in n.state_w.iter_mut().zip(facts::parts(given, FACTS)) {
            for part in parts.into_iter().flatten() {
                for (j, x) in rows[part].iter().enumerate() {
                    // `add_facts` interleaves two rows, which brings the order of the
                    // file into that of the accumulators.
                    let d = &mut r.0[if FACTS != 0 { j } else { stored(j) }];
                    *d = d.checked_add(*x as i8).ok_or("the two rows for the state of a man add up to more than a byte")?;
                }
            }
        }
        n.small = n.state_w[facts::wide(FACTS)..].iter().all(|r| r.0.iter().all(|x| x.unsigned_abs() <= 63));
        if FACTS & facts::SHELTER != 0 {
            // `nothing_near` takes one weight from another, and 255 would not fit into the two bytes it has for the result.
            let first = facts::at(FACTS | facts::STATE, facts::SHELTER);
            if n.state_w[first..first + 120].iter().any(|r| r.0.contains(&i8::MIN)) {
                return Err("a weight of -128 in the rows for squares near a king: the trainer never writes one".into());
            }
            n.nothing_near();
        }
        // `with_states` fills its lists up with this row; `add_facts` has one of its own.
        if FACTS == 0 && n.state_w[0].0.iter().any(|&x| x != 0) {
            return Err("the row of a pawn on a1 is not empty".into());
        }
    }
    if !DEEP {
        for d in n.out_b.iter_mut() {
            *d = i32::from_le_bytes(take(4).try_into().unwrap());
        }
    }
    for s in n.stacks.iter_mut() {
        let w = take(L2 * 2 * L1);
        for (at, x) in w.iter().enumerate() {
            let (i, j) = (at / (2 * L1), at % (2 * L1));
            let r = (j / 4 + 16 - i) % 16;
            if r < KEEP {
                s.w2[j / 64 * KEEP + r][j % 64] = *x as i8;
            } else if *x != 0 {
                return Err("the second layer has weights outside its rotations".into());
            }
        }
        let [w4a, w4b] = &mut s.w4;
        let mut floats = |part: &mut [f32]| {
            let bytes = take(4 * part.len());
            for (d, x) in part.iter_mut().zip(bytes.chunks_exact(4)) {
                *d = f32::from_le_bytes(x.try_into().unwrap());
            }
        };
        floats(&mut s.s2);
        floats(&mut s.b2);
        for t in s.third.iter_mut() {
            // In the file by neuron, then by input.
            let mut w = [[0f32; 32]; 32];
            w.iter_mut().for_each(|r| floats(r));
            for (r, row) in w.iter().enumerate() {
                for (c, x) in row.iter().enumerate() {
                    t.w[c][r] = *x;
                }
            }
        }
        s.third.iter_mut().for_each(|t| floats(&mut t.b));
        s.third.iter_mut().for_each(|t| floats(&mut t.out));
        floats(w4a);
        floats(w4b);
        floats(std::slice::from_mut(&mut s.b4));
    }
    Ok(Box::leak(n))
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Acc([i16; L1]);

/// How one perspective sees the board: king bucket offset and square flip.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct View {
    base: u16,
    flip: u8,
}

#[inline(always)]
fn view(net: &Net, persp: usize, king: usize) -> View {
    let k = king ^ (persp * 56);
    let h = if k & 7 >= 4 { 7 } else { 0 };
    View { base: net.bucket[k ^ h] as u16 * 768, flip: (persp * 56) as u8 ^ h as u8 }
}

#[inline(always)]
fn feature(persp: usize, v: View, piece: u8, sq: usize) -> usize {
    let enemy = (piece >> 3) as usize ^ persp;
    v.base as usize + enemy * 384 + (piece & 7) as usize * 64 + (sq ^ v.flip as usize)
}

#[inline(always)]
pub fn output_bucket(p: &Position) -> usize {
    let men = ((p.occ().count_ones() as usize - 2) / 4).min(7);
    if OUT_BUCKETS == 8 {
        return men;
    }
    // With 18 men or more: is there a queen, do the kings stand on different halves of the board.
    // With fewer: queens; rooks only; rooks and knights or bishops; neither queens nor rooks.
    let queen = p.types[QUEEN] != 0;
    4 * men
        + if men >= 4 {
            2 * !queen as usize + ((p.king_sq(WHITE) ^ p.king_sq(BLACK)) >> 2 & 1) as usize
        } else if queen {
            0
        } else if p.types[ROOK] != 0 {
            1 + (p.types[KNIGHT] | p.types[BISHOP] != 0) as usize
        } else {
            3
        }
}

#[derive(Clone, Copy)]
struct Slot {
    acc: [Acc; 2],
    view: [View; 2],
    ok: [bool; 2],
    add: [(u8, u8); 2],
    sub: [(u8, u8); 2],
    n_add: u8,
    n_sub: u8,
}

#[derive(Clone, Copy)]
struct Cache {
    acc: Acc,
    types: [Bb; 6],
    colors: [Bb; 2],
}

/// Asks for the rows of feature weights that the last move adds and removes, for a position
/// that is really going to be evaluated. When the move is made would be too early: almost half
/// of these positions never get an evaluation (it is in the hash table, or the king is in
/// check), and their rows would only drive other data out of the caches.
#[inline(always)]
fn fetch_rows(net: &Net, s: &Slot) {
    #[cfg(target_arch = "x86_64")]
    for persp in 0..2 {
        for i in 0..2 {
            for (list, n) in [(&s.add, s.n_add), (&s.sub, s.n_sub)] {
                if i < n as usize {
                    let (pc, sq) = list[i];
                    let row = &net.ft_w[feature(persp, s.view[persp], pc, sq as usize)] as *const FtRow as *const i8;
                    for line in (0..std::mem::size_of::<FtRow>()).step_by(64) {
                        // SAFETY: the address lies inside the row.
                        unsafe { std::arch::x86_64::_mm_prefetch(row.add(line), std::arch::x86_64::_MM_HINT_T0) };
                    }
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (net, s);
}

/// Asks for the rows of all facts: a cache line each, spread over a table of three megabytes, so that
/// some of them are in no near cache.
#[inline(always)]
fn fetch_facts(net: &Net, rows: &Rows) {
    #[cfg(target_arch = "x86_64")]
    for list in &rows.row {
        for &r in &list[..rows.n] {
            // SAFETY: the address lies inside the table.
            unsafe { std::arch::x86_64::_mm_prefetch(net.state_w.as_ptr().add(r as usize) as *const i8, std::arch::x86_64::_MM_HINT_T0) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (net, rows);
}

/// Accumulator stack of one search thread. Updates are lazy: a move only records
/// which pieces changed, and the numbers are brought up to date when a position
/// is actually evaluated.
pub struct NnState {
    net: Option<&'static Net>,
    slots: Vec<Slot>,
    top: usize,
    /// Last accumulator seen for each (perspective, bucket, mirror), so that a
    /// king crossing the centre costs a few updates rather than a full rebuild.
    cache: Vec<Cache>,
    /// Attacks of both sides in the position evaluated last, and its key.
    attacks: (u64, [Attacked; 2]),
    /// With facts: more about the same position, and the rows of its facts.
    known: Attacks,
    rows: Box<Rows>,
}

#[inline(always)]
fn upd<const A: usize, const S: usize>(dst: &mut Acc, src: &Acc, add: [&FtRow; A], sub: [&FtRow; S]) {
    for i in 0..L1 {
        let mut v = src.0[i];
        for a in add {
            v = v.wrapping_add(a[i].into());
        }
        for s in sub {
            v = v.wrapping_sub(s[i].into());
        }
        dst.0[i] = v;
    }
}

/// acc += rows of `add` - rows of `sub`, and `to` = acc. Some registers at a time, so
/// that a piece of the numbers stays in them until all its rows are added.
#[cfg(target_feature = "avx512bw")]
#[inline(always)]
fn apply(acc: &mut Acc, to: &mut Acc, w: &[FtRow], add: &[usize], sub: &[usize]) {
    use core::arch::x86_64::*;
    const REGS: usize = if L1 % 256 == 0 { 8 } else { 1 };
    // SAFETY: every read and write stays inside rows and accumulators of L1 numbers.
    unsafe {
        let row = |f: usize, at: usize| {
            let r = w[f].as_ptr();
            if DEEP {
                _mm512_cvtepi8_epi16(_mm256_loadu_si256((r as *const i8).add(at) as *const _))
            } else {
                _mm512_loadu_si512((r as *const i16).add(at) as *const _)
            }
        };
        for at in (0..L1).step_by(32 * REGS) {
            let mut v = [_mm512_setzero_si512(); REGS];
            for k in 0..REGS {
                v[k] = _mm512_load_si512(acc.0.as_ptr().add(at + 32 * k) as *const _);
            }
            for &f in add {
                for k in 0..REGS {
                    v[k] = _mm512_add_epi16(v[k], row(f, at + 32 * k));
                }
            }
            for &f in sub {
                for k in 0..REGS {
                    v[k] = _mm512_sub_epi16(v[k], row(f, at + 32 * k));
                }
            }
            for k in 0..REGS {
                _mm512_store_si512(acc.0.as_mut_ptr().add(at + 32 * k) as *mut _, v[k]);
                _mm512_store_si512(to.0.as_mut_ptr().add(at + 32 * k) as *mut _, v[k]);
            }
        }
    }
}

#[cfg(not(target_feature = "avx512bw"))]
#[inline(always)]
fn apply(acc: &mut Acc, to: &mut Acc, w: &[FtRow], add: &[usize], sub: &[usize]) {
    for &f in add {
        let a = *acc;
        upd(acc, &a, [&w[f]], []);
    }
    for &f in sub {
        let a = *acc;
        upd(acc, &a, [], [&w[f]]);
    }
    *to = *acc;
}

impl Default for NnState {
    fn default() -> Self {
        Self::new()
    }
}

impl NnState {
    pub fn new() -> NnState {
        let blank = Slot {
            acc: [Acc([0; L1]); 2],
            view: [View::default(); 2],
            ok: [false; 2],
            add: [(0, 0); 2],
            sub: [(0, 0); 2],
            n_add: 0,
            n_sub: 0,
        };
        let c = Cache { acc: Acc([0; L1]), types: [0; 6], colors: [0; 2] };
        let mut s = NnState {
            net: default_net(),
            slots: vec![blank; MAX_PLY + 8],
            top: 0,
            cache: vec![c; 4 * KING_BUCKETS],
            attacks: Default::default(),
            known: Default::default(),
            rows: Box::new(Rows::new()),
        };
        s.set_net(s.net);
        s
    }

    #[inline(always)]
    pub fn active(&self) -> bool {
        self.net.is_some()
    }

    pub fn set_net(&mut self, n: Option<&'static Net>) {
        self.net = n;
        self.clear_cache();
        if let Some(n) = n {
            self.rows.set_second(n.second);
        }
    }

    pub fn clear_cache(&mut self) {
        for c in self.cache.iter_mut() {
            c.types = [0; 6];
            c.colors = [0; 2];
            c.acc = Acc(self.net.map_or([0; L1], |n| n.ft_b));
        }
    }

    pub fn reset(&mut self, p: &Position) {
        self.top = 0;
        if self.active() {
            self.refresh(p, WHITE, 0);
            self.refresh(p, BLACK, 0);
        }
    }

    #[inline(always)]
    pub fn push(&mut self, p: &Position, mv: Move) {
        let Some(net) = self.net else { return };
        let prev = self.slots[self.top].view;
        self.top += 1;
        let s = &mut self.slots[self.top];
        s.ok = [false; 2];
        s.view = prev;
        let (from, to, fl) = (mv.from(), mv.to(), mv.flag());
        let us = p.stm as usize;
        let pc = p.board[from];
        s.sub[0] = (pc, from as u8);
        s.add[0] = (if mv.is_promo() { make_piece(us, mv.promo_type()) } else { pc }, to as u8);
        s.n_add = 1;
        s.n_sub = 1;
        if mv.is_capture() {
            let cs = if fl == flag::EP { to ^ 8 } else { to };
            s.sub[1] = (p.board[cs], cs as u8);
            s.n_sub = 2;
        } else if fl == flag::CASTLE_K || fl == flag::CASTLE_Q {
            let r = make_piece(us, ROOK);
            let (rf, rt) = if fl == flag::CASTLE_K { (to + 1, to - 1) } else { (to - 2, to + 1) };
            s.sub[1] = (r, rf as u8);
            s.add[1] = (r, rt as u8);
            s.n_add = 2;
            s.n_sub = 2;
        }
        if (pc & 7) as usize == KING {
            s.view[us] = view(net, us, to);
        }
    }

    #[inline(always)]
    pub fn pop(&mut self) {
        if self.active() {
            self.top -= 1;
        }
    }

    /// Adds up the sums of slot `at` anew for one view. `p` is the position of the top slot; no move
    /// after slot `at` may have changed this view.
    fn refresh(&mut self, p: &Position, persp: usize, at: usize) {
        let net = self.net.unwrap();
        let v = view(net, persp, p.king_sq(persp));
        // The men of that slot: those of p with the later moves taken back.
        let (mut types, mut colors) = (p.types, p.colors);
        for s in &self.slots[at + 1..=self.top] {
            for &(pc, sq) in s.add[..s.n_add as usize].iter().chain(&s.sub[..s.n_sub as usize]) {
                types[(pc & 7) as usize] ^= bit(sq as usize);
                colors[(pc >> 3) as usize] ^= bit(sq as usize);
            }
        }
        let mirrored = (v.flip & 7 != 0) as usize;
        let c = &mut self.cache[(v.base as usize / 768) * 4 + persp * 2 + mirrored];
        let w = &net.ft_w;
        let mut add = [0usize; 32];
        let mut sub = [0usize; 32];
        let (mut na, mut ns) = (0, 0);
        for col in 0..2 {
            for pt in 0..6 {
                let now = colors[col] & types[pt];
                let old = c.colors[col] & c.types[pt];
                let pc = make_piece(col, pt);
                let mut b = now & !old;
                while b != 0 {
                    add[na] = feature(persp, v, pc, pop(&mut b));
                    na += 1;
                }
                let mut b = old & !now;
                while b != 0 {
                    sub[ns] = feature(persp, v, pc, pop(&mut b));
                    ns += 1;
                }
            }
        }
        let s = &mut self.slots[at];
        apply(&mut c.acc, &mut s.acc[persp], w, &add[..na], &sub[..ns]);
        c.types = types;
        c.colors = colors;
        s.view[persp] = v;
        s.ok[persp] = true;
    }

    /// Does the part of an evaluation that has to wait for memory, before it is certain that the
    /// evaluation is needed.
    pub fn prepare(&mut self, p: &Position) {
        if let Some(net) = self.net {
            let s = &self.slots[self.top];
            if s.ok != [true; 2] {
                fetch_rows(net, s);
                self.bring_up(p, WHITE);
                self.bring_up(p, BLACK);
            }
        }
    }

    fn bring_up(&mut self, p: &Position, persp: usize) {
        if self.slots[self.top].ok[persp] {
            return;
        }
        let v = self.slots[self.top].view[persp];
        let mut i = self.top;
        while !self.slots[i].ok[persp] {
            // Another view further down, or a very long gap: rebuild. But not only for this node: the
            // sums of the node right after the king's move, or after a long gap those of the parent,
            // serve the other nodes below it as well. (Otherwise five of nine rebuilds after a king's
            // move would repeat the work of an earlier one.)
            let far = i == 0 || self.top - i > 8;
            if far || self.slots[i - 1].view[persp] != v {
                if far {
                    i = i.max(self.top.saturating_sub(1));
                }
                self.refresh(p, persp, i);
                break;
            }
            i -= 1;
        }
        let w = &self.net.unwrap().ft_w;
        while i < self.top {
            let (lo, hi) = self.slots.split_at_mut(i + 1);
            let src = &lo[i].acc[persp];
            let d = &mut hi[0];
            let f = |x: (u8, u8)| &w[feature(persp, v, x.0, x.1 as usize)];
            let dst = &mut d.acc[persp];
            match (d.n_add, d.n_sub) {
                (1, 1) => upd(dst, src, [f(d.add[0])], [f(d.sub[0])]),
                (1, 2) => upd(dst, src, [f(d.add[0])], [f(d.sub[0]), f(d.sub[1])]),
                _ => upd(dst, src, [f(d.add[0]), f(d.add[1])], [f(d.sub[0]), f(d.sub[1])]),
            }
            d.ok[persp] = true;
            i += 1;
        }
    }

    /// What the opponent attacks, if this position has just been evaluated and is
    /// not a check: then `Position::node_info` would find the same.
    #[inline(always)]
    pub fn enemy_attacks(&self, p: &Position) -> Option<[Bb; 4]> {
        (SW > 0 && FACTS == 0 && self.attacks.0 == p.key && p.checkers == 0).then(|| self.attacks.1[p.stm as usize ^ 1].by)
    }

    /// The same for a network with facts, which finds out all that `node_info` needs.
    #[inline(always)]
    pub fn known(&self, p: &Position) -> Option<&Attacks> {
        (FACTS != 0 && self.attacks.0 == p.key && p.checkers == 0).then_some(&self.known)
    }

    /// How many rows of facts the last evaluation has added for each view.
    pub fn rows_added(&self) -> usize {
        self.rows.n
    }

    /// The evaluation without processor-specific instructions, for the tests.
    pub fn evaluate_plain(&mut self, p: &Position) -> i32 {
        self.evaluate(p);
        let (us, s) = (p.stm as usize, &self.slots[self.top]);
        let net = self.net.unwrap();
        if FACTS != 0 {
            let flip = [s.view[0].flip, s.view[1].flip];
            facts::collect_plain::<{ FACTS | facts::STATE }>(p, flip, &mut self.rows, &mut self.known);
            let tail = add_facts_plain(net, [s.last(us), s.last(us ^ 1)], &self.rows, us);
            return second_layer_plain([&s.acc[us].0, &s.acc[us ^ 1].0], &tail, &net.stacks[output_bucket(p)]);
        }
        second_layer_plain([&s.acc[us].0, &s.acc[us ^ 1].0], &with_states(net, p, s, &self.attacks.1), &net.stacks[output_bucket(p)])
    }

    pub fn evaluate(&mut self, p: &Position) -> i32 {
        let top = &self.slots[self.top];
        fetch_rows(self.net.unwrap(), top);
        if FACTS != 0 {
            // The order saves waiting, 2% of the time: the facts are found while the rows of the moved
            // men are on their way, and the rows of the facts come while the sums are brought up to date.
            // From the kings themselves, not from the slot: the slot may not be up to date yet.
            let flip = [WHITE, BLACK].map(|side| view(self.net.unwrap(), side, p.king_sq(side)).flip);
            facts::collect::<{ FACTS | facts::STATE }>(p, flip, &mut self.rows, &mut self.known);
            self.attacks.0 = p.key;
            fetch_facts(self.net.unwrap(), &self.rows);
        }
        self.bring_up(p, WHITE);
        self.bring_up(p, BLACK);
        let us = p.stm as usize;
        let s = &self.slots[self.top];
        let b = output_bucket(p);
        let n = self.net.unwrap();
        if DEEP {
            if FACTS != 0 {
                let tail = add_facts(n, [s.last(us), s.last(us ^ 1)], &mut self.rows, us);
                return second_layer([&s.acc[us].0, &s.acc[us ^ 1].0], &tail, &n.stacks[b]);
            }
            if SW > 0 {
                self.attacks = (p.key, attacked(p));
            }
            return second_layer([&s.acc[us].0, &s.acc[us ^ 1].0], &with_states(n, p, s, &self.attacks.1), &n.stacks[b]);
        }
        let (w0, w1) = n.out_w[b].split_at(L1);
        let sum = dot(&s.acc[us].0, w0).wrapping_add(dot(&s.acc[us ^ 1].0, w1));
        sum.wrapping_add(n.out_b[b]) / DIV
    }
}

/// Sum of v * v / 2 * w with v = clamp(a >> 2, 0, 255). The halved square fits
/// i16, so the weights may use most of the i16 range. Lanes may wrap; the total
/// does not.
#[cfg(target_feature = "avx512bw")]
#[inline(always)]
fn dot(a: &[i16; L1], w: &[i16]) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(w.len() == L1);
    unsafe {
        let zero = _mm512_setzero_si512();
        let top = _mm512_set1_epi16(255);
        let mut s0 = zero;
        let mut s1 = zero;
        let mut i = 0;
        while i < L1 {
            for (k, s) in [&mut s0, &mut s1].into_iter().enumerate() {
                let o = i + k * 32;
                let v = _mm512_srai_epi16::<2>(_mm512_loadu_si512(a.as_ptr().add(o) as *const _));
                let v = _mm512_min_epi16(_mm512_max_epi16(v, zero), top);
                let q = _mm512_srli_epi16::<1>(_mm512_mullo_epi16(v, v));
                let w = _mm512_loadu_si512(w.as_ptr().add(o) as *const _);
                #[cfg(target_feature = "avx512vnni")]
                {
                    *s = _mm512_dpwssd_epi32(*s, q, w);
                }
                #[cfg(not(target_feature = "avx512vnni"))]
                {
                    *s = _mm512_add_epi32(*s, _mm512_madd_epi16(q, w));
                }
            }
            i += 64;
        }
        _mm512_reduce_add_epi32(_mm512_add_epi32(s0, s1))
    }
}

#[cfg(not(target_feature = "avx512bw"))]
#[inline(always)]
fn dot(a: &[i16; L1], w: &[i16]) -> i32 {
    let mut s = 0i32;
    for i in 0..L1 {
        let v = (a[i] >> 2).clamp(0, 255) as i32;
        s = s.wrapping_add((v * v >> 1) * w[i] as i32);
    }
    s
}

/// The last SW neurons of both sides (side to move first), attacks included.
#[repr(C, align(64))]
struct Tail([[i16; SW]; 2]);

/// Adds the rows of all attacked men to the end of both accumulators.
///
/// A man is attacked by the other side's pawns (class 0), else minor pieces (1),
/// else rooks (2), else queen or king (3); its state is 2 * class, plus 1 if a man
/// of its own side defends it. The kings themselves have no state.
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn with_states(n: &Net, p: &Position, s: &Slot, a: &[Attacked; 2]) -> Tail {
    if SW == 0 {
        return Tail([[0; SW]; 2]);
    }
    // For each class, the men attacked by that class or a lower one.
    let men = [p.colors[0] & !p.types[KING], p.colors[1] & !p.types[KING]];
    let hit = [0, 1, 2, 3].map(|class| men[0] & a[1].by[class] | men[1] & a[0].by[class]);
    let kept = men[0] & a[0].by[3] | men[1] & a[1].by[3];
    let count = hit[3].count_ones() as usize;
    let rows = state_rows(p, &s.view, &hit, kept);
    let us = p.stm as usize;
    let acc = |persp: usize| s.acc[persp].0[L1 - SW..].try_into().unwrap();
    add_rows(n, [acc(us), acc(us ^ 1)], [&rows[us], &rows[us ^ 1]], count)
}

/// The rows of `state_w` for the men in hit[3], as White and as Black see them,
/// in the same order; the rest of the list is 0, which is an empty row.
///
/// All 64 squares are worked on at once, and VBMI2 then moves the bytes of the
/// squares in question to the front, so there is no loop and nothing to guess.
#[cfg(all(target_feature = "avx512vbmi2", target_feature = "avx512bw"))]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn state_rows(p: &Position, view: &[View; 2], hit: &[Bb; 4], kept: Bb) -> [[u16; 32]; 2] {
    use core::arch::x86_64::*;
    unsafe {
        let table = |t: [i8; 16]| _mm512_broadcast_i32x4(_mm_loadu_si128(t.as_ptr() as *const _));
        let two = _mm512_set1_epi8(2);
        let mut state = _mm512_set1_epi8(6);
        for class in 0..3 {
            state = _mm512_mask_sub_epi8(state, hit[class], state, two);
        }
        state = _mm512_mask_add_epi8(state, kept, state, _mm512_set1_epi8(1));
        // A row is 64 * (12 * state + 6 * enemy + type) + square.
        let state = _mm512_shuffle_epi8(table([0, 12, 24, 36, 48, 60, 72, 84, 0, 0, 0, 0, 0, 0, 0, 0]), state);
        let board = _mm512_loadu_si512(p.board.as_ptr() as *const _);
        const SQUARES: [u8; 64] = {
            let mut t = [0; 64];
            let mut i = 0;
            while i < 64 {
                t[i] = i as u8;
                i += 1;
            }
            t
        };
        let squares = _mm512_loadu_si512(SQUARES.as_ptr() as *const _);
        let kinds = [
            [0, 1, 2, 3, 4, 5, 0, 0, 6, 7, 8, 9, 10, 11, 0, 0],
            [6, 7, 8, 9, 10, 11, 0, 0, 0, 1, 2, 3, 4, 5, 0, 0],
        ];
        let mut out = [[0u16; 32]; 2];
        for persp in 0..2 {
            let high = _mm512_add_epi8(state, _mm512_shuffle_epi8(table(kinds[persp]), board));
            let low = _mm512_xor_si512(squares, _mm512_set1_epi8(view[persp].flip as i8));
            let high = _mm512_maskz_compress_epi8(hit[3], high);
            let low = _mm512_maskz_compress_epi8(hit[3], low);
            let high = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(high));
            let low = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(low));
            let row = _mm512_or_si512(_mm512_slli_epi16::<6>(high), low);
            _mm512_storeu_si512(out[persp].as_mut_ptr() as *mut _, row);
        }
        out
    }
}

#[cfg(not(all(target_feature = "avx512vbmi2", target_feature = "avx512bw")))]
#[inline(always)]
fn state_rows(p: &Position, view: &[View; 2], hit: &[Bb; 4], kept: Bb) -> [[u16; 32]; 2] {
    let mut out = [[0u16; 32]; 2];
    let mut b = hit[3];
    let mut i = 0;
    while b != 0 {
        let sq = pop(&mut b);
        let at = |x: Bb| (x >> sq) as usize & 1;
        let state = 2 * (3 - at(hit[0]) - at(hit[1]) - at(hit[2])) + at(kept);
        for persp in 0..2 {
            // These rows do not depend on the king bucket.
            let v = View { base: 0, ..view[persp] };
            out[persp][i] = (state * 768 + feature(persp, v, p.board[sq], sq)) as u16;
        }
        i += 1;
    }
    out
}

#[cfg(target_feature = "avx512bw")]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn add_rows(n: &Net, acc: [&[i16; SW]; 2], rows: [&[u16; 32]; 2], count: usize) -> Tail {
    use core::arch::x86_64::*;
    let mut out = Tail([[0; SW]; 2]);
    // Eight rows are enough in most positions. Always adding eight, some of them
    // empty, is cheaper than a loop whose end cannot be predicted.
    let count = count.max(8);
    unsafe {
        for block in (0..SW).step_by(64) {
            let mut v = [[_mm512_setzero_si512(); 2]; 2];
            for i in 0..count {
                for side in 0..2 {
                    let w = (n.state_w.as_ptr().add(rows[side][i] as usize) as *const i8).add(block);
                    for k in 0..2 {
                        let x = _mm512_cvtepi8_epi16(_mm256_loadu_si256(w.add(32 * k) as *const _));
                        v[side][k] = _mm512_add_epi16(v[side][k], x);
                    }
                }
            }
            for side in 0..2 {
                for k in 0..2 {
                    let at = block + 32 * k;
                    let x = _mm512_add_epi16(v[side][k], _mm512_loadu_si512(acc[side].as_ptr().add(at) as *const _));
                    _mm512_storeu_si512(out.0[side].as_mut_ptr().add(at) as *mut _, x);
                }
            }
        }
    }
    out
}

#[cfg(not(target_feature = "avx512bw"))]
#[inline(always)]
fn add_rows(n: &Net, acc: [&[i16; SW]; 2], rows: [&[u16; 32]; 2], count: usize) -> Tail {
    let mut out = Tail([*acc[0], *acc[1]]);
    for side in 0..2 {
        for &r in &rows[side][..count] {
            for (d, &w) in out.0[side].iter_mut().zip(&n.state_w[r as usize].0) {
                *d = d.wrapping_add(w as i16);
            }
        }
    }
    out
}

impl Slot {
    /// The last SW neurons of one accumulator.
    #[inline(always)]
    fn last(&self, persp: usize) -> &[i16; SW] {
        self.acc[persp].0[L1 - SW..].try_into().unwrap()
    }
}

/// Adds the rows of all facts to the end of both accumulators (side to move first),
/// two or four rows at a time: their bytes are interleaved, and one instruction adds
/// neighbours to 16-bit numbers. Interleaving works within 128-bit parts, so the
/// lower halves of the parts come out first, just as the accumulators are stored.
#[cfg(target_feature = "avx512bw")]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn add_facts(n: &Net, acc: [&[i16; SW]; 2], rows: &mut Rows, us: usize) -> Tail {
    use core::arch::x86_64::*;
    let mut out = Tail([[0; SW]; 2]);
    let count = rows.n;
    // The last ones get empty rows for company.
    for list in rows.row.iter_mut() {
        for x in &mut list[count..count + 3] {
            *x = LAST_ROWS as u16;
        }
    }
    let lists = [&rows.row[us], &rows.row[us ^ 1]];
    // SAFETY: at most three rows behind the first `count` are read; all numbers of rows are inside the
    // table, whose rows have SW bytes.
    unsafe {
        let ones = _mm512_set1_epi8(1);
        for block in (0..SW).step_by(64) {
            let start = |at: usize| [0, 1].map(|side: usize| _mm512_loadu_si512(acc[side].as_ptr().add(block + at) as *const _));
            let (mut a, mut b) = (start(0), start(32));
            let load = |side: usize, i: usize| {
                let r = *lists[side].get_unchecked(i) as usize;
                _mm512_load_si512((n.state_w.as_ptr().add(r) as *const i8).add(block) as *const _)
            };
            let mut add = |side: usize, x, y| {
                a[side] = _mm512_add_epi16(a[side], _mm512_maddubs_epi16(ones, _mm512_unpacklo_epi8(x, y)));
                b[side] = _mm512_add_epi16(b[side], _mm512_maddubs_epi16(ones, _mm512_unpackhi_epi8(x, y)));
            };
            // Finer states are sums of two rows of the file and need their whole byte.
            let mut i = 0;
            let to = if n.small { rows.wide } else { count };
            while i < to {
                for side in 0..2 {
                    add(side, load(side, i), load(side, i + 1));
                }
                i += 2;
            }
            while i < count {
                for side in 0..2 {
                    let two = |i: usize| _mm512_add_epi8(load(side, i), load(side, i + 1));
                    add(side, two(i), two(i + 2));
                }
                i += 4;
            }
            for side in 0..2 {
                let to = out.0[side].as_mut_ptr().add(block);
                _mm512_store_si512(to as *mut _, a[side]);
                _mm512_store_si512(to.add(32) as *mut _, b[side]);
            }
        }
    }
    out
}

#[cfg(not(target_feature = "avx512bw"))]
#[inline(always)]
fn add_facts(n: &Net, acc: [&[i16; SW]; 2], rows: &mut Rows, us: usize) -> Tail {
    add_facts_plain(n, acc, rows, us)
}

/// The same for any processor.
fn add_facts_plain(n: &Net, acc: [&[i16; SW]; 2], rows: &Rows, us: usize) -> Tail {
    let mut out = Tail([[0; SW]; 2]);
    for side in 0..2 {
        let mut sum = [0i16; SW];
        for &r in &rows.row[us ^ side][..rows.n] {
            for (d, &w) in sum.iter_mut().zip(&n.state_w[r as usize].0) {
                *d = d.wrapping_add(w as i16);
            }
        }
        for j in 0..SW {
            let at = stored(j);
            out.0[side][at] = acc[side][at].wrapping_add(sum[j]);
        }
    }
    out
}

#[repr(C, align(64))]
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
struct Table([u8; 128]);

/// (v * v + 128) >> 8 for v < 128. From 128 on it is that of v - 128, and v - 64 more.
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
static SQUARES: Table = {
    let mut t = [0; 128];
    let mut v = 0;
    while v < 128 {
        t[v] = (v * v + 128 >> 8) as u8;
        v += 1;
    }
    Table(t)
};

/// Two registers of 16-bit numbers as bytes, clamped to 0 .. 255. In assembly, because the
/// compiler makes two maxima and two minima out of the intrinsic function and packs then.
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
#[inline(always)]
fn pack(a: core::arch::x86_64::__m512i, b: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512i {
    let x;
    // SAFETY: works on these registers only, and AVX-512 is there (see cfg).
    unsafe {
        core::arch::asm!("vpackuswb {0}, {1}, {2}", out(zmm_reg) x, in(zmm_reg) a, in(zmm_reg) b, options(pure, nomem, nostack, preserves_flags));
    }
    x
}

/// Repeats a statement for r = 0 .. KEEP, with r a constant.
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
macro_rules! each_rotation {
    ($r:ident => $body:expr) => { each_rotation!(@ $r $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    (@ $r:ident $body:expr, $($k:literal)*) => { $( { const $r: usize = $k; if $r < KEEP { $body; } } )* };
}

/// The evaluation of a network of format 3 from the accumulators, whose last SW
/// entries are replaced by `tail`:
///
///     a = (v * v + 128) >> 8 with v = clamp(acc, 0, 255)       0 .. 254
///     y = (w2 * a) * s2 + b2
///     evaluation = 400 * (w4[0] . clamp(y, 0, 1) + w4[1] . min(y * y, 1) + b4)
///
/// The f32 operations and their order are part of the format, so that every
/// computer gets the same bits; hence no fused multiply-add.
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn second_layer(acc: [&[i16; L1]; 2], tail: &Tail, s: &Stack) -> i32 {
    use core::arch::x86_64::*;
    unsafe {
        let table = [0, 1].map(|k| _mm512_load_si512(SQUARES.0.as_ptr().add(64 * k) as *const _));
        let c64 = _mm512_set1_epi8(64);
        let mut part = [_mm512_setzero_si512(); 16];
        let mut w = s.w2.as_ptr();
        for (side, acc) in acc.into_iter().enumerate() {
            for i in (0..L1).step_by(64) {
                let a = if i < L1 - SW { acc.as_ptr() } else { tail.0[side].as_ptr().wrapping_sub(L1 - SW) };
                let get = |o: usize| _mm512_loadu_si512(a.wrapping_add(o) as *const _);
                // Packing clamps to 0 .. 255; then the squares are looked up by the lower seven
                // bits, and the rest is added where the eighth is set.
                let v = pack(get(i), get(i + 32));
                let low = _mm512_permutex2var_epi8(table[0], v, table[1]);
                let x = _mm512_mask_add_epi8(low, _mm512_movepi8_mask(v), low, _mm512_sub_epi8(v, c64));
                each_rotation!(R => part[R] = _mm512_dpbusd_epi32(part[R], x, _mm512_load_si512(w.add(R) as *const _)));
                w = w.add(KEEP);
            }
        }
        let mut sum = part[0];
        each_rotation!(R => if R > 0 { sum = _mm512_add_epi32(sum, _mm512_alignr_epi32::<{ R as i32 }>(part[R], part[R])) });
        let y = _mm512_mul_ps(_mm512_cvtepi32_ps(sum), _mm512_load_ps(s.s2.as_ptr()));
        let y = _mm512_add_ps(y, _mm512_load_ps(s.b2.as_ptr()));
        let one = _mm512_set1_ps(1.0);
        let clipped = _mm512_min_ps(_mm512_max_ps(y, _mm512_setzero_ps()), one);
        let square = _mm512_min_ps(_mm512_mul_ps(y, y), one);
        let mut t = _mm512_setzero_ps();
        if L3 > 0 {
            let mut x = [0f32; 32];
            _mm512_storeu_ps(x.as_mut_ptr(), clipped);
            _mm512_storeu_ps(x.as_mut_ptr().add(16), square);
            for l in s.third.iter() {
                // Four partial sums, as in the trainer: the order is part of the format, and no addition
                // has to wait for the one before.
                let mut part = [[_mm512_setzero_ps(); 2]; 4];
                for (j, (x, w)) in x.iter().zip(&l.w).enumerate() {
                    let x = _mm512_set1_ps(*x);
                    for (k, part) in part[j % 4].iter_mut().enumerate() {
                        *part = _mm512_add_ps(*part, _mm512_mul_ps(x, _mm512_load_ps(w.as_ptr().add(16 * k))));
                    }
                }
                for k in 0..2 {
                    let sum = _mm512_add_ps(_mm512_add_ps(part[0][k], part[1][k]), _mm512_add_ps(part[2][k], part[3][k]));
                    let z = _mm512_add_ps(_mm512_load_ps(l.b.as_ptr().add(16 * k)), sum);
                    let z = _mm512_min_ps(_mm512_max_ps(z, _mm512_setzero_ps()), one);
                    t = _mm512_add_ps(t, _mm512_mul_ps(z, _mm512_load_ps(l.out.as_ptr().add(16 * k))));
                }
            }
        }
        let low = _mm512_mul_ps(clipped, _mm512_load_ps(s.w4[0].as_ptr()));
        t = if L3 > 0 { _mm512_add_ps(t, low) } else { low };
        t = _mm512_add_ps(t, _mm512_mul_ps(square, _mm512_load_ps(s.w4[1].as_ptr())));
        let t = _mm256_add_ps(_mm512_castps512_ps256(t), _mm512_extractf32x8_ps::<1>(t));
        let t = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps::<1>(t));
        let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
        let t = _mm_cvtss_f32(t) + _mm_cvtss_f32(_mm_movehdup_ps(t));
        ((t + s.b4) * SCALE as f32) as i32
    }
}

#[cfg(not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni")))]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn second_layer(acc: [&[i16; L1]; 2], tail: &Tail, s: &Stack) -> i32 {
    second_layer_plain(acc, tail, s)
}

/// The same for any processor, written so that compilers can use what it has.
fn second_layer_plain(acc: [&[i16; L1]; 2], tail: &Tail, s: &Stack) -> i32 {
    let mut part = [[0i32; 16]; KEEP];
    for (side, acc) in acc.into_iter().enumerate() {
        for i in (0..L1).step_by(64) {
            let a = if i < L1 - SW { &acc[i..i + 64] } else { &tail.0[side][i + SW - L1..][..64] };
            let x = squares(a.try_into().unwrap());
            for (r, part) in part.iter_mut().enumerate() {
                add_products(part, &x, &s.w2[(side * L1 + i) / 64 * KEEP + r]);
            }
        }
    }
    let mut sum = [0i32; 16];
    for (r, part) in part.iter().enumerate() {
        for g in 0..16 {
            sum[(g + 16 - r) % 16] += part[g];
        }
    }
    let mut x = [0f32; 32];
    for i in 0..16 {
        let y = sum[i] as f32 * s.s2[i] + s.b2[i];
        x[i] = y.max(0.0).min(1.0);
        x[16 + i] = (y * y).min(1.0);
    }
    let mut t = [0f32; 16];
    for l in s.third.iter() {
        let mut part = [[0f32; 32]; 4];
        for (j, (x, w)) in x.iter().zip(&l.w).enumerate() {
            for (d, w) in part[j % 4].iter_mut().zip(w) {
                *d += x * w;
            }
        }
        for r in 0..32 {
            let z = l.b[r] + ((part[0][r] + part[1][r]) + (part[2][r] + part[3][r]));
            t[r % 16] += z.max(0.0).min(1.0) * l.out[r];
        }
    }
    for i in 0..32 {
        t[i % 16] += x[i] * s.w4[i / 16][i % 16];
    }
    for half in [8, 4, 2, 1] {
        for i in 0..half {
            t[i] += t[i + half];
        }
    }
    ((t[0] + s.b4) * SCALE as f32) as i32
}

/// (v * v + 128) >> 8 with v = clamp(a, 0, 255), in the order of the file.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn squares(a: &[i16; 64]) -> [i16; 64] {
    let mut x = [0i16; 64];
    for u in 0..8 {
        for k in 0..8 {
            let v = a[8 * u + k].clamp(0, 255) as u16;
            x[8 * UNITS[u] + k] = (v * v + 128 >> 8) as i16;
        }
    }
    x
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn squares(a: &[i16; 64]) -> [i16; 64] {
    use core::arch::wasm32::*;
    let mut x = [0i16; 64];
    for i in 0..8 {
        // SAFETY: 8 numbers each from and to arrays of 64.
        unsafe {
            let v = v128_load(a.as_ptr().add(8 * i) as *const v128);
            let v = i16x8_min(i16x8_max(v, i16x8_splat(0)), i16x8_splat(255));
            let v = u16x8_shr(i16x8_add(i16x8_mul(v, v), i16x8_splat(128)), 8);
            v128_store(x.as_mut_ptr().add(8 * i) as *mut v128, v);
        }
    }
    x
}

/// to[g] += the four products of group g.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn add_products(to: &mut [i32; 16], x: &[i16; 64], w: &[i8; 64]) {
    // Pairs first: processors have an instruction for sums of two i16 products.
    let mut pairs = [0i32; 32];
    for (k, p) in pairs.iter_mut().enumerate() {
        *p = x[2 * k] as i32 * w[2 * k] as i32 + x[2 * k + 1] as i32 * w[2 * k + 1] as i32;
    }
    for g in 0..16 {
        to[g] += pairs[2 * g] + pairs[2 * g + 1];
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn add_products(to: &mut [i32; 16], x: &[i16; 64], w: &[i8; 64]) {
    use core::arch::wasm32::*;
    for i in 0..4 {
        // SAFETY: 16 numbers each from arrays of 64, and 4 of 16.
        unsafe {
            let w = v128_load(w.as_ptr().add(16 * i) as *const v128);
            let x = x.as_ptr().add(16 * i) as *const v128;
            let a = i32x4_dot_i16x8(v128_load(x), i16x8_extend_low_i8x16(w));
            let b = i32x4_dot_i16x8(v128_load(x.add(1)), i16x8_extend_high_i8x16(w));
            let s = i32x4_add(i32x4_shuffle::<0, 2, 4, 6>(a, b), i32x4_shuffle::<1, 3, 5, 7>(a, b));
            let to = to.as_mut_ptr().add(4 * i) as *mut v128;
            v128_store(to, i32x4_add(v128_load(to), s));
        }
    }
}
