//! Efficiently updatable network: (768 mirrored inputs -> L1) x 2 with squared
//! clipped ReLU, and behind it, chosen by the number of pieces,
//!
//! * one output neuron (file format 2 in docs/FORMATS.md), or
//! * a second layer of L2 neurons and an output (format 3 there).
//!
//! In format 3 the last SW neurons of each side also know which men are attacked,
//! by what, and whether they are defended. Few men are attacked at a time, so
//! their part of the sum is not kept up to date but added up for each evaluation.
//! With facts (facts.rs) the same neurons also learn about free
//! squares, attacks around the kings, checks, pins and pawns. A network may also have
//! rows for the relations between the men (rel.rs, docs/RELATIONS.md), which many more
//! neurons see; what they add is kept apart (kept.rs) and joins the sums at the end.

use crate::facts::{self, Attacks, Rows};
use crate::kept::{Kept, Sum};
use crate::position::Position;
use crate::rel::{self, Rel, RELW};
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
const _: () = assert!(RELW == 0 || FACTS != 0, "relations need a network with facts");
/// Blocks of 64 inputs of the second layer.
const BLOCKS: usize = if DEEP { 2 * L1 / 64 } else { 0 };
/// Scale of the accumulators.
const QA: i32 = if DEEP { 255 } else { 1020 };
const QB: i32 = 1024;
const SCALE: i32 = 400;
/// 65025 / 2 * QB / SCALE, see "Format 2" in docs/FORMATS.md.
const DIV: i32 = 83232;

pub(crate) const fn env_or(v: Option<&str>, default: usize) -> usize {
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
    /// The relations, and perhaps last layers for a cheap look without them.
    rel: Option<Box<Rel>>,
    cheap: bool,
    first: [Stack; if RELW > 0 { OUT_BUCKETS } else { 0 }],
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
    extra: Option<&'static Vec<Extra>>,
    /// AVX2 only: multiply with VNNI, see `has_vnni`.
    vnni: bool,
    third: [Third; L3 / 32],
}

/// The third layer: z = b + w * (clamp(y, 0, 1), min(y * y, 1)), clamped to 0 .. 1 and weighted with `out`. Inputs and weights are whole
/// numbers: an input counts in steps of 1 / `STEPS`, a weight in steps of its neuron, whose largest one is `LARGEST` of them. So the sums are exact in
/// any order, and the weights take half of the memory. No sum can run over: 32 * STEPS * LARGEST < 2^31. (Whole numbers in the small layers
/// are a public way.)
#[repr(C, align(64))]
struct Third {
    /// For two inputs after each other: their weights for all neurons, side by side. (Not `w`: who still reads that as floats shall not compile.)
    twos: [[i16; 64]; 16],
    /// What a sum of 1 is worth, by neuron.
    unit: [f32; 32],
    b: [f32; 32],
    out: [f32; 32],
}
const STEPS: f32 = 4096.0;
const LARGEST: f64 = 16383.0;
const _: () = assert!(32.0 * STEPS as f64 * LARGEST < 2147483648.0);

impl Third {
    /// The weights as they stand in the file: by neuron, then by input. (With one that is no number the unit is none either, and the file is refused.)
    fn set(&mut self, w: &[[f32; 32]; 32]) {
        for (r, row) in w.iter().enumerate() {
            let most = row.iter().fold(0f64, |m, &x| if x.is_finite() { m.max(x.abs() as f64) } else { f64::INFINITY });
            let step = most / LARGEST;
            self.unit[r] = (step / STEPS as f64) as f32;
            for (c, &x) in row.iter().enumerate() {
                self.twos[c / 2][2 * r + c % 2] = if most > 0.0 { (x as f64 / step).round() as i16 } else { 0 };
            }
        }
    }
}

/// The network is worked out in one of three ways: with AVX-512, if there are VBMI and VNNI (AMD since Zen 4; Intel's Ice Lake,
/// Tiger Lake and Rocket Lake, and its servers since then); with AVX2 (module `avx2`); or by plain loops, on any processor.
const WIDE: bool = cfg!(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"));
const AVX2: bool = cfg!(target_feature = "avx2") && !WIDE;

/// Can the AVX2 code use the instruction that adds four products to a 32-bit number (VNNI)? Intel's processors since the 12th generation
/// have it as AVX-VNNI, without AVX-512; all others have to add two products in 16 bits, see `Extra`. Asked when a network is loaded, unless
/// the program is made for such processors only. BOJE_VNNI=no does without it, to compare the two.
fn has_vnni() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    return cfg!(any(target_feature = "avxvnni", all(target_feature = "avx512vnni", target_feature = "avx512vl")))
        || std::arch::is_x86_feature_detected!("avxvnni") && std::env::var_os("BOJE_VNNI").is_none_or(|x| x != "no");
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    false
}

/// Instructions that pack or unpack interleave their two registers in units of 8 neurons. So the neurons are stored in an order
/// that this turns into the right one. Input p of the second layer is found here in the sums,
pub(crate) const fn in_sums(p: usize) -> usize {
    if WIDE && DEEP {
        p / 64 * 64 + [0, 32, 8, 40, 16, 48, 24, 56][p / 8 % 8] + p % 8
    } else if AVX2 && DEEP {
        p / 32 * 32 + [0, 16, 8, 24][p / 8 % 4] + p % 8
    } else {
        p
    }
}

/// here in a row of feature weights (for AVX2, two rows are interleaved when they are added),
const fn in_rows(p: usize) -> usize {
    if AVX2 {
        p
    } else {
        in_sums(p)
    }
}

/// and here in a row for the last neurons: `add_facts` interleaves two of them as well.
const fn in_facts(p: usize) -> usize {
    if FACTS != 0 {
        p
    } else {
        in_rows(p)
    }
}

/// maddubs multiplies bytes and adds two neighbouring products in 16 bits. With inputs up to 254 there is room for two
/// weights of the same sign only if they add up to at most 129. What a pair has beyond that is taken out of its first weight
/// and stands in a second set of weights for the same block of inputs. `places` sees to it that few blocks need one: in the
/// network of version 18 only those of the last neurons.
#[repr(C, align(64))]
struct Extra {
    w: [[i8; 64]; KEEP],
    block: usize,
}
const PAIR: i32 = 129;

/// Where neuron j of the file is among the inputs of the second layer: neurons change places so that few pairs of weights are beyond
/// `PAIR`. They may do that wherever they meet the same outputs: in their group of four, and with the groups 16, 32, ... further on.
/// Only the last SW neurons stay among themselves, as only they have rows for the facts, and so do those that see relations. `sets`: the
/// weights of all second layers. Where nothing is added in 16 bits (`tight` is false), all stay in their places.
fn places(sets: &[&[u8]], tight: bool) -> Vec<usize> {
    let mut groups: Vec<[usize; 4]> = (0..L1 / 4).map(|g| [4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3]).collect();
    if tight && DEEP {
        // All weights that a neuron meets: in every set, on both sides, for every rotation.
        let met: Vec<Vec<i16>> = (0..L1).map(|j| {
            let at = |c: usize| (2 * ((j / 4 + 16 - c / 2) % 16) + c % 2) * L1 + j;
            sets.iter().flat_map(|w| (0..2 * KEEP).map(move |c| w[at(c)] as i8 as i16)).collect()
        }).collect();
        let beyond = |a: usize, b: usize| met[a].iter().zip(&met[b]).filter(|(x, y)| (*x + *y).abs() > PAIR as i16).count();
        let paired = |[a, b, c, d]: [usize; 4]| [[a, b, c, d], [a, c, b, d], [a, d, b, c]].map(|x| (beyond(x[0], x[1]) + beyond(x[2], x[3]), x)).into_iter().min().unwrap();
        let mut left: Vec<usize> = groups.iter_mut().map(|x| { let n; (n, *x) = paired(*x); n }).collect();
        let free = (L1 - SW) / 4;
        let related = |g: usize| 4 * g >= L1 - RELW;
        for g in 0..free {
            while left[g] > 0 {
                // The exchange with another group that helps most.
                let mut best = (0, 0, (0, [0; 4]), (0, [0; 4]));
                for h in (g % 16..free).step_by(16).filter(|&h| h != g && related(h) == related(g)) {
                    for k in 0..16 {
                        let (mut x, mut y) = (groups[g], groups[h]);
                        std::mem::swap(&mut x[k / 4], &mut y[k % 4]);
                        let (x, y) = (paired(x), paired(y));
                        let gain = (left[g] + left[h]).saturating_sub(x.0 + y.0);
                        if gain > best.0 {
                            best = (gain, h, x, y);
                        }
                    }
                }
                let (gain, h, x, y) = best;
                if gain == 0 {
                    break;
                }
                (left[g], groups[g]) = x;
                (left[h], groups[h]) = y;
            }
        }
    }
    let mut to = vec![0; L1];
    for (at, j) in groups.into_iter().flatten().enumerate() {
        to[j] = at;
    }
    to
}

/// Makes all pairs of weights fit, see `Extra`.
fn split(w2: &mut [[i8; 64]]) -> Option<&'static Vec<Extra>> {
    let mut extra = Vec::new();
    for (block, rows) in w2.chunks_exact_mut(KEEP).enumerate() {
        let mut e = Extra { w: [[0; 64]; KEEP], block };
        for (w, more) in rows.iter_mut().zip(&mut e.w) {
            for k in (0..64).step_by(2) {
                let both = w[k] as i32 + w[k + 1] as i32;
                let over = both - both.clamp(-PAIR, PAIR);
                w[k] = (w[k] as i32 - over) as i8;
                more[k] = over as i8;
            }
        }
        if e.w.as_flattened().iter().any(|&x| x != 0) {
            extra.push(e);
        }
    }
    (!extra.is_empty()).then(|| &*Box::leak(Box::new(extra)))
}

static mut NET: *const Net = std::ptr::null();
/// The network inside this program. Built with BOJE_STUB=1 there is none.
pub static EMBEDDED: &[u8] = include_bytes!(env!("BOJE_NET_FILE"));

/// The network that new searchers start with, if there is one.
pub fn default_net() -> Option<&'static Net> {
    unsafe { NET.as_ref() }
}

pub fn set_default(n: &'static Net) {
    unsafe { NET = n };
}

/// Loads the network named by the environment variable BOJE_EVAL, or else the
/// embedded one. If that fails the program ends: going on with another brain, or with
/// the hand-written evaluation, would make every measurement worthless without a word.
pub fn init() {
    if default_net().is_some() {
        return;
    }
    let r = match std::env::var("BOJE_EVAL") {
        Ok(f) if !f.is_empty() => load_file(&f),
        _ if EMBEDDED.is_empty() => return,
        _ => read(EMBEDDED).map(settle),
    };
    match r {
        Ok(n) => set_default(n),
        Err(e) => {
            println!("info string network not usable, BOJE ends: {e}");
            eprintln!("BOJE: network not usable: {e}");
            std::process::exit(1);
        }
    }
}

impl Net {
    /// What a user should know about this network.
    pub fn about(&self) -> Option<String> {
        self.rel.as_ref().filter(|_| RELW > 0).map(|r| r.about())
    }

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
            for p in 0..SW {
                let b = &mut self.ft_b[L1 - SW + in_sums(p)];
                *b = b.wrapping_add(none[in_facts(p)] as i16);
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
    read(&b).map(settle)
}

pub fn load_bytes(b: &[u8]) -> Result<&'static Net, String> {
    read(b).map(settle)
}

/// For tests: with everything that `evaluate_plain` needs.
pub fn load_whole(b: &[u8]) -> Result<&'static Net, String> {
    read(b).map(|n| &*Box::leak(n))
}

/// Networks live until the program ends; a handful of loads costs little. Those with true pairs drop the rows that only a slow
/// control needs.
fn settle(mut n: Box<Net>) -> &'static Net {
    if std::env::var("BOJE_ANEW").is_err() && !cfg!(any(feature = "check", feature = "same")) {
        n.rel.iter_mut().for_each(|r| r.without_control());
    }
    Box::leak(n)
}

fn read(b: &[u8]) -> Result<Box<Net>, String> {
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
    if u(20) & 1 == 0 {
        return Err("a network that does not mirror the files: this program always does".into());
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
    let vnni = has_vnni();
    let tight = AVX2 && !vnni;
    let place = places(&b[need - behind..need].chunks_exact(behind / OUT_BUCKETS).collect::<Vec<_>>(), tight);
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
            to[in_rows(place[j]) * size..][..size].copy_from_slice(x);
        }
        if AVX2 && DEEP {
            // 128 more, so that they count as bytes without a sign: see `avx2::two_rows`.
            to.iter_mut().for_each(|x| *x ^= 128);
        }
    }
    let mut i16s = |dst: &mut [i16], place: &dyn Fn(usize) -> usize| {
        for (j, x) in take(2 * dst.len()).chunks_exact(2).enumerate() {
            dst[place(j)] = i16::from_le_bytes([x[0], x[1]]);
        }
    };
    i16s(&mut n.ft_b, &|j| in_sums(place[j]));
    for r in n.out_w.iter_mut() {
        i16s(r, &|j| j);
    }
    if SW > 0 {
        let rows: Vec<&[u8]> = (0..facts::in_file(given | facts::STATE)).map(|_| take(SW)).collect();
        for (r, parts) in n.state_w.iter_mut().zip(facts::parts(given, FACTS)) {
            for part in parts.into_iter().flatten() {
                for (j, x) in rows[part].iter().enumerate() {
                    let d = &mut r.0[in_facts(place[L1 - SW + j] + SW - L1)];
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
        read_stack(s, &place, vnni, &mut take)?;
    }
    let mut rest = &b[need..];
    n.rel = rel::load(rest, &place)?;
    if let Some(r) = &n.rel {
        rest = &rest[r.bytes..];
        // Behind the relations: last layers for a cheap look without them, in the form of the others.
        if rest.starts_with(b"BOJEFST1") {
            let Some(layers) = rest.get(8..8 + behind) else { return Err("the layers for the cheap look are cut off".into()) };
            let mut o = 0;
            let mut take = |bytes: usize| {
                o += bytes;
                &layers[o - bytes..o]
            };
            for s in n.first.iter_mut() {
                read_stack(s, &place, vnni, &mut take)?;
            }
            n.cheap = true;
            rest = &rest[8 + behind..];
        }
    }
    if !rest.is_empty() {
        return Err(format!("{} bytes behind the network that this program does not understand", rest.len()));
    }
    Ok(n)
}

/// The last layers for one number of men. `place`: see `places`.
fn read_stack<'a>(s: &mut Stack, place: &[usize], vnni: bool, take: &mut impl FnMut(usize) -> &'a [u8]) -> Result<(), String> {
    let w = take(L2 * 2 * L1);
    for (at, x) in w.iter().enumerate() {
        let (i, j) = (at / (2 * L1), at % (2 * L1));
        let r = (j / 4 + 16 - i) % 16;
        if r < KEEP {
            let p = j / L1 * L1 + place[j % L1];
            s.w2[p / 64 * KEEP + r][p % 64] = *x as i8;
        } else if *x != 0 {
            return Err("the second layer has weights outside its rotations".into());
        }
    }
    s.vnni = vnni;
    s.extra = if AVX2 && !vnni { split(&mut s.w2) } else { None };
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
        t.set(&w);
    }
    s.third.iter_mut().for_each(|t| floats(&mut t.b));
    s.third.iter_mut().for_each(|t| floats(&mut t.out));
    floats(w4a);
    floats(w4b);
    floats(std::slice::from_mut(&mut s.b4));
    let third = s.third.iter().flat_map(|t| t.unit.iter().chain(&t.b).chain(&t.out));
    if !s.s2.iter().chain(&s.b2).chain(s.w4.as_flattened()).chain([&s.b4]).chain(third).all(|x| x.is_finite()) {
        return Err("a weight of the last layers is no number: the file is damaged".into());
    }
    Ok(())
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

/// Asks for the rows of feature weights that the last move adds and removes.
///
/// Without relations: for a position that is really going to be evaluated, into the first cache. When the move is made would be too early:
/// almost half of these positions never get an evaluation (it is in the hash table, or the king is in check), and their rows would only drive
/// other data out of the caches.
///
/// With relations: when the move is made, into the second cache, where they are in nobody's way, and not again when the position is evaluated
/// (`NnState::ask_at_the_move`). Of all tables this is the one whose rows are needed soonest after they are asked for, so on a full computer
/// the sums would stand waiting for them. The moves are the same either way.
#[inline(always)]
fn fetch_rows(net: &Net, s: &Slot) {
    #[cfg(target_arch = "x86_64")]
    const CACHE: i32 = if RELW > 0 { std::arch::x86_64::_MM_HINT_T1 } else { std::arch::x86_64::_MM_HINT_T0 };
    #[cfg(target_arch = "x86_64")]
    for persp in 0..2 {
        for i in 0..2 {
            for (list, n) in [(&s.add, s.n_add), (&s.sub, s.n_sub)] {
                if i < n as usize {
                    let (pc, sq) = list[i];
                    let row = &net.ft_w[feature(persp, s.view[persp], pc, sq as usize)] as *const FtRow as *const i8;
                    for line in (0..std::mem::size_of::<FtRow>()).step_by(64) {
                        // SAFETY: the address lies inside the row.
                        unsafe { std::arch::x86_64::_mm_prefetch::<CACHE>(row.add(line)) };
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
    /// One, or none in a program without relations.
    looks: [Box<Looks>; if RELW > 0 { 1 } else { 0 }],
}

/// What a network with relations needs besides.
struct Looks {
    /// What they add to the sums.
    kept: Kept,
    /// The last neurons' sums of the cheap look, and the key of its position.
    tail: Tail,
    first: u64,
    /// The last full look: key of the position (0: none), its place, whose turn it was, and the men on the board. As long as nothing else has
    /// been looked at, the sums of that place, `tail` and the facts are this position's.
    last: (u64, usize, usize),
    board: [u8; 64],
    /// All relations are added up anew each time (BOJE_ANEW=1): the slow control.
    anew: bool,
}

#[inline(always)]
fn upd<const A: usize, const S: usize>(dst: &mut Acc, src: &Acc, add: [&FtRow; A], sub: [&FtRow; S]) {
    #[cfg(all(target_feature = "avx2", not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))))]
    if DEEP {
        return avx2::upd(dst, src, add, sub);
    }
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
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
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

#[cfg(not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni")))]
#[inline(always)]
fn apply(acc: &mut Acc, to: &mut Acc, w: &[FtRow], add: &[usize], sub: &[usize]) {
    #[cfg(target_feature = "avx2")]
    if DEEP {
        return avx2::apply(acc, to, w, add, sub);
    }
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
            looks: std::array::from_fn(|_| Box::new(Looks { kept: Kept::default(), tail: Tail([[0; SW]; 2]), first: 0, last: (0, 0, 0), board: [NO_PIECE; 64], anew: std::env::var("BOJE_ANEW").is_ok() })),
        };
        s.set_net(s.net);
        s
    }

    /// The slow control from now on, see `Looks::anew`.
    pub fn slow(&mut self) {
        self.looks.iter_mut().for_each(|k| k.anew = true);
    }

    #[inline(always)]
    pub fn active(&self) -> bool {
        self.net.is_some()
    }

    /// Another network. `reset` has to come before the next evaluation, as for every new position.
    pub fn set_net(&mut self, n: Option<&'static Net>) {
        self.net = n;
        self.clear_cache();
        if let Some(n) = n {
            self.rows.set_second(n.second);
        }
    }

    /// Forgets everything that was worked out with a network: the sums kept for each king's zone, those in the slots, what
    /// relations add to them, the last neurons of the cheap look, and the facts, whose rows depend on the network
    /// (`Rows::set_second`). What stays behind here is taken for sums of the next network.
    pub fn clear_cache(&mut self) {
        for c in self.cache.iter_mut() {
            c.types = [0; 6];
            c.colors = [0; 2];
            c.acc = Acc(self.net.map_or([0; L1], |n| n.ft_b));
        }
        for s in self.slots.iter_mut() {
            s.ok = [false; 2];
        }
        self.attacks.0 = 0;
        for k in self.looks.iter_mut() {
            k.kept.forget();
            k.first = 0;
            k.last.0 = 0;
        }
    }

    /// The relations of this network, if they are kept up to date.
    #[inline(always)]
    fn related(&self) -> Option<&'static Rel> {
        let k = self.looks.first()?;
        self.net.and_then(|n| n.rel.as_deref()).filter(|_| !k.anew)
    }

    /// What turns a square into the view of each side. From the kings themselves, not from the slot: the slot may not be up to
    /// date yet.
    #[inline(always)]
    fn flips(&self, p: &Position) -> [u8; 2] {
        [WHITE, BLACK].map(|side| view(self.net.unwrap(), side, p.king_sq(side)).flip)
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

    /// After `push`: asks for the rows of this move, whether the position gets a look or not, see `fetch_rows`.
    #[inline(always)]
    pub fn ask_at_the_move(&self) {
        if RELW > 0 {
            if let Some(net) = self.net {
                fetch_rows(net, &self.slots[self.top]);
            }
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
            if RELW > 0 && self.related().is_some() {
                if self.stands_still(p) {
                    return;
                }
                self.look_around(p);
            }
            let s = &self.slots[self.top];
            if s.ok != [true; 2] {
                if RELW == 0 {
                    fetch_rows(net, s);
                }
                self.bring_up(p, WHITE);
                self.bring_up(p, BLACK);
            }
        }
    }

    /// What every look needs: the facts about the position and the men's sums of this place in the tree, as far as they are not
    /// there already. The order saves waiting, 2% of the time: the facts are found while the rows of the moved men are on their
    /// way, and the rows of the facts come while the sums are brought up to date.
    #[inline(always)]
    fn prepare_look(&mut self, p: &Position) {
        if RELW == 0 {
            let top = &self.slots[self.top];
            fetch_rows(self.net.unwrap(), top);
        }
        if FACTS != 0 {
            self.look_around(p);
            fetch_facts(self.net.unwrap(), &self.rows);
        }
        self.bring_up(p, WHITE);
        self.bring_up(p, BLACK);
    }

    /// The facts about the position, unless they are there already. (Without relations they never are.)
    #[inline(always)]
    fn look_around(&mut self, p: &Position) {
        if RELW == 0 || self.attacks.0 != p.key {
            facts::collect::<{ FACTS | facts::STATE }>(p, self.flips(p), &mut self.rows, &mut self.known);
            self.attacks.0 = p.key;
        }
    }

    /// Has this network relations, and last layers for a cheap look that comes first?
    #[inline(always)]
    pub fn two_looks(&self) -> bool {
        self.related().is_some() && self.net.is_some_and(|n| n.cheap)
    }

    /// The cheap look: without the relations. (Of this and the next ones nothing is left in a program without relations: `assert`.)
    pub fn first_look(&mut self, p: &Position) -> i32 {
        assert!(RELW > 0);
        self.prepare_look(p);
        let (n, us, s, k) = (self.net.unwrap(), p.stm as usize, &self.slots[self.top], self.looks.first_mut().unwrap());
        k.tail = add_facts(n, [s.last(us), s.last(us ^ 1)], &mut self.rows, us);
        k.first = p.key;
        k.last.0 = 0;
        second_layer([&s.acc[us].0, &s.acc[us ^ 1].0], None, &k.tail, &n.first[output_bucket(p)])
    }

    /// The full one, after the cheap one or without it.
    pub fn second_look(&mut self, p: &Position) -> i32 {
        assert!(RELW > 0);
        let Some(r) = self.related() else { return self.evaluate(p) };
        if let Some(v) = self.same_men(p) {
            return v;
        }
        let (n, us, flip) = (self.net.unwrap(), p.stm as usize, self.flips(p));
        // True pairs need nothing but the position: they are found first, and their rows are on their way while the facts are
        // found and the men's sums brought up to date.
        if r.pairs() {
            self.find(r, p, flip);
        }
        // The cheap look may have been taken at another place of the tree, where the same position came up: the search gets here
        // without one of its own if the hash table knows the position's cheap value. The last neurons' sums belong to the position
        // and serve here too, but the men's sums belong to the place, and those of this one may still wait for the last moves.
        let known = self.looks.iter().any(|k| k.first == p.key);
        if !known || self.slots[self.top].ok != [true; 2] {
            self.prepare_look(p);
        }
        if !r.pairs() {
            // Since the cheap look at this position the search may have prepared another one: then the known attack sets are not
            // this one's.
            self.look_around(p);
            self.find(r, p, flip);
        }
        let (s, k) = (&self.slots[self.top], self.looks.first_mut().unwrap());
        if !known {
            k.tail = add_facts(n, [s.last(us), s.last(us ^ 1)], &mut self.rows, us);
        }
        k.first = 0;
        k.last = (p.key, self.top, us);
        k.board = p.board;
        let sums = k.kept.add(r, self.top);
        for (tail, side) in k.tail.0.iter_mut().zip([us, us ^ 1]) {
            const BOTH: usize = if SW < RELW { SW } else { RELW };
            for (a, b) in tail[SW - BOTH..].iter_mut().zip(&sums[side].0[RELW - BOTH..]) {
                *a = a.wrapping_add(*b);
            }
        }
        second_layer([&s.acc[us].0, &s.acc[us ^ 1].0], Some([&sums[us], &sums[us ^ 1]]), &k.tail, &n.stacks[output_bucket(p)])
    }

    /// Is this the position of the last full look, but perhaps for the side to move, and is everything still there that was added up for it? The
    /// facts may be another position's by now (`prepare`), and the place may have got another move since then: it is not brought up to date.
    #[inline(always)]
    fn stands_still(&self, p: &Position) -> bool {
        self.looks.first().is_some_and(|k| k.last.0 != 0 && k.last.1 == self.top && self.attacks.0 == k.last.0 && self.slots[self.top].ok == [true; 2] && k.board == p.board)
    }

    /// The full look at the position that was looked at last, but for the side to move: after a pass the same men stand on the same squares, and
    /// neither facts nor relations ask whose turn it is. So all sums are there, only the sides change places.
    #[inline(always)]
    fn same_men(&mut self, p: &Position) -> Option<i32> {
        if !self.stands_still(p) {
            return None;
        }
        let k = self.looks.first_mut()?;
        let (_, place, us) = k.last;
        let me = p.stm as usize;
        if me != us {
            k.tail.0.swap(0, 1);
        }
        k.last = (p.key, place, me);
        self.attacks.0 = p.key;
        let (s, sums) = (&self.slots[place], k.kept.at(place));
        Some(second_layer([&s.acc[me].0, &s.acc[me ^ 1].0], Some([&sums[me], &sums[me ^ 1]]), &k.tail, &self.net?.stacks[output_bucket(p)]))
    }

    #[inline(always)]
    fn find(&mut self, r: &Rel, p: &Position, flip: [u8; 2]) {
        self.looks.iter_mut().for_each(|k| k.kept.find(r, p, &self.known.sets, flip, self.top));
    }

    /// The same with all relations added up one by one.
    #[cold]
    fn slow_look(&mut self, p: &Position) -> i32 {
        assert!(RELW > 0);
        self.prepare_look(p);
        let r = self.net.unwrap().rel.as_ref().unwrap();
        let (us, s) = (p.stm as usize, &self.slots[self.top]);
        let mut sums = [s.acc[0].0, s.acc[1].0];
        r.add(p, self.flips(p), &mut sums);
        let last = |side: usize| sums[side][L1 - SW..].try_into().unwrap();
        let n = self.net.unwrap();
        let tail = add_facts(n, [last(us), last(us ^ 1)], &mut self.rows, us);
        second_layer([&sums[us], &sums[us ^ 1]], None, &tail, &n.stacks[output_bucket(p)])
    }

    /// The value of a look by a state that has kept nothing from this search, all relations added up one by one.
    #[cfg(any(feature = "check", feature = "same"))]
    pub fn look_anew(&self, p: &Position, cheap: bool) -> i32 {
        thread_local!(static OTHER: std::cell::RefCell<(NnState, u32)> = std::cell::RefCell::new((NnState::new(), 0)));
        OTHER.with_borrow_mut(|(s, n)| {
            // The sums of the men may start from those kept for the king's zone, which other tests compare with plain ones; now and then from nothing.
            if *n % 64 == 0 || !s.net.zip(self.net).is_some_and(|(a, b)| std::ptr::eq(a, b)) {
                s.set_net(self.net);
                s.slow();
            }
            *n += 1;
            (s.looks[0].first, s.looks[0].last.0, s.attacks.0) = (0, 0, 0);
            s.reset(p);
            if cheap { s.first_look(p) } else { s.evaluate(p) }
        })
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
            let mut sums = [s.acc[0].0, s.acc[1].0];
            if let Some(r) = &net.rel {
                r.add(p, flip, &mut sums);
            }
            let last = |side: usize| sums[side][L1 - SW..].try_into().unwrap();
            let tail = add_facts_plain(net, [last(us), last(us ^ 1)], &self.rows, us);
            return second_layer_plain([&sums[us], &sums[us ^ 1]], &tail, &net.stacks[output_bucket(p)]);
        }
        second_layer_plain([&s.acc[us].0, &s.acc[us ^ 1].0], &with_states(net, p, s, &self.attacks.1), &net.stacks[output_bucket(p)])
    }

    pub fn evaluate(&mut self, p: &Position) -> i32 {
        if RELW > 0 && self.net.is_some_and(|n| n.rel.is_some()) {
            // Through pointers, which cost nothing in the end: rustc inlines nothing at all, not the smallest function, into those
            // from which it can follow the calls too far, and the search would be one of them.
            type Look = fn(&mut NnState, &Position) -> i32;
            const FAST: Look = NnState::second_look;
            const SLOW: Look = NnState::slow_look;
            return if self.related().is_some() { FAST(self, p) } else { SLOW(self, p) };
        }
        self.prepare_look(p);
        let us = p.stm as usize;
        let s = &self.slots[self.top];
        let b = output_bucket(p);
        let n = self.net.unwrap();
        if DEEP {
            if FACTS != 0 {
                let tail = add_facts(n, [s.last(us), s.last(us ^ 1)], &mut self.rows, us);
                return second_layer([&s.acc[us].0, &s.acc[us ^ 1].0], None, &tail, &n.stacks[b]);
            }
            if SW > 0 {
                self.attacks = (p.key, attacked(p));
            }
            return second_layer([&s.acc[us].0, &s.acc[us ^ 1].0], None, &with_states(n, p, s, &self.attacks.1), &n.stacks[b]);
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

#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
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

#[cfg(all(target_feature = "avx2", not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))))]
use avx2::{add_facts, add_rows};

#[cfg(not(target_feature = "avx2"))]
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
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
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

#[cfg(not(target_feature = "avx2"))]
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
        for p in 0..SW {
            let at = in_sums(p);
            out.0[side][at] = acc[side][at].wrapping_add(sum[in_facts(p)]);
        }
    }
    out
}

#[repr(C, align(64))]
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
struct Table([u8; 128]);

#[repr(C, align(64))]
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
struct Lanes([i32; 16]);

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
#[cfg(target_feature = "avx2")]
macro_rules! each_rotation {
    ($r:ident => $body:expr) => { each_rotation!(@ $r $body, 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15) };
    (@ $r:ident $body:expr, $($k:literal)*) => { $( { const $r: usize = $k; if $r < KEEP { $body; } } )* };
}

/// The evaluation of a network of format 3 from the accumulators, whose last SW
/// entries are replaced by `tail`, and from `more`, what relations add to the last
/// RELW of them (`tail` has it already):
///
///     a = (v * v + 128) >> 8 with v = clamp(acc, 0, 255)       0 .. 254
///     y = (w2 * a) * s2 + b2
///     evaluation = 400 * (w4[0] . clamp(y, 0, 1) + w4[1] . min(y * y, 1) + b4), and what a third layer adds (`Third`)
///
/// The f32 operations and their order are part of the format, so that every
/// computer gets the same bits; hence no fused multiply-add.
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn second_layer(acc: [&[i16; L1]; 2], more: Option<[&Sum; 2]>, tail: &Tail, s: &Stack) -> i32 {
    use core::arch::x86_64::*;
    unsafe {
        let table = [0, 1].map(|k| _mm512_load_si512(SQUARES.0.as_ptr().add(64 * k) as *const _));
        let c64 = _mm512_set1_epi8(64);
        let mut part = [_mm512_setzero_si512(); 16];
        let mut w = s.w2.as_ptr();
        for (side, acc) in acc.into_iter().enumerate() {
            for i in (0..L1).step_by(64) {
                let a = if i < L1 - SW { acc.as_ptr() } else { tail.0[side].as_ptr().wrapping_sub(L1 - SW) };
                let get = |o: usize| {
                    let x = _mm512_loadu_si512(a.wrapping_add(o) as *const _);
                    match more {
                        Some(more) if (L1 - RELW..L1 - SW).contains(&i) => _mm512_add_epi16(x, _mm512_load_si512(more[side].0.as_ptr().add(o - (L1 - RELW)) as *const _)),
                        _ => x,
                    }
                };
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
            // The inputs as whole numbers, two in each lane.
            let whole = |x| _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(STEPS))));
            let mut x = Lanes([0; 16]);
            _mm512_store_si512(x.0.as_mut_ptr() as *mut _, _mm512_inserti64x4::<1>(_mm512_castsi256_si512(whole(clipped)), whole(square)));
            for l in s.third.iter() {
                // Four partial sums: no addition has to wait for the one before.
                let mut part = [[_mm512_setzero_si512(); 2]; 4];
                for (j, (x, w)) in x.0.iter().zip(&l.twos).enumerate() {
                    let x = _mm512_set1_epi32(*x);
                    for (k, part) in part[j % 4].iter_mut().enumerate() {
                        *part = _mm512_dpwssd_epi32(*part, x, _mm512_load_si512(w.as_ptr().add(32 * k) as *const _));
                    }
                }
                for k in 0..2 {
                    let sum = _mm512_add_epi32(_mm512_add_epi32(part[0][k], part[1][k]), _mm512_add_epi32(part[2][k], part[3][k]));
                    let sum = _mm512_mul_ps(_mm512_cvtepi32_ps(sum), _mm512_load_ps(l.unit.as_ptr().add(16 * k)));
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

#[cfg(all(target_feature = "avx2", not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))))]
use avx2::second_layer;

#[cfg(not(target_feature = "avx2"))]
#[cfg_attr(feature = "prof", inline(never))]
#[cfg_attr(not(feature = "prof"), inline(always))]
fn second_layer(acc: [&[i16; L1]; 2], more: Option<[&Sum; 2]>, tail: &Tail, s: &Stack) -> i32 {
    let Some(more) = more else { return second_layer_plain(acc, tail, s) };
    let mut sums = acc.map(|x| *x);
    for (sums, more) in sums.iter_mut().zip(more) {
        sums[L1 - RELW..].iter_mut().zip(&more.0).for_each(|(a, &b)| *a = a.wrapping_add(b));
    }
    second_layer_plain([&sums[0], &sums[1]], tail, s)
}

/// The same for any processor, written so that compilers can use what it has.
fn second_layer_plain(acc: [&[i16; L1]; 2], tail: &Tail, s: &Stack) -> i32 {
    let mut part = [[0i32; 16]; KEEP];
    let inputs = |block: usize| {
        let (side, i) = (block * 64 / L1, block * 64 % L1);
        let a = if i < L1 - SW { &acc[side][i..i + 64] } else { &tail.0[side][i + SW - L1..][..64] };
        squares(a.try_into().unwrap())
    };
    for block in 0..BLOCKS {
        let x = inputs(block);
        for (r, part) in part.iter_mut().enumerate() {
            add_products(part, &x, &s.w2[block * KEEP + r]);
        }
    }
    for e in s.extra.into_iter().flatten() {
        let x = inputs(e.block);
        for (part, w) in part.iter_mut().zip(&e.w) {
            add_products(part, &x, w);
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
    // The nearest whole number, the even one of two: so far up floats have no places behind the point, and the number stands in the last bits.
    let whole = x.map(|x| (x * STEPS + 12582912.0).to_bits() as i16 as i32);
    for l in s.third.iter() {
        let mut sum = [0i32; 32];
        for (x, w) in whole.as_chunks::<2>().0.iter().zip(&l.twos) {
            for (d, w) in sum.iter_mut().zip(w.as_chunks::<2>().0) {
                *d += x[0] * w[0] as i32 + x[1] * w[1] as i32;
            }
        }
        for r in 0..32 {
            let z = l.b[r] + sum[r] as f32 * l.unit[r];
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

/// (v * v + 128) >> 8 with v = clamp(a, 0, 255), in the order of the weights of the second layer.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn squares(a: &[i16; 64]) -> [i16; 64] {
    let mut x = [0i16; 64];
    for (p, x) in x.iter_mut().enumerate() {
        let v = a[in_sums(p)].clamp(0, 255) as u16;
        *x = (v * v + 128 >> 8) as i16;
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

/// The network on processors that have AVX2 but not the parts of AVX-512 used above: Intel's since 2013 (Haswell) but for those named
/// at `WIDE`, so also its home processors since the 12th generation; AMD's before Zen 4. Registers have half the size and there are 16
/// of them. All results are the same, bit by bit.
#[cfg(all(target_feature = "avx2", not(all(target_feature = "avx512vbmi", target_feature = "avx512vnni"))))]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;
    use core::mem::MaybeUninit;

    /// A row of zeros, see `two_rows`. Taken through an empty piece of assembly, so that the compiler does not see the constant: it would interleave
    /// with it in a way of its own, by two shuffles instead of one.
    #[inline(always)]
    fn empty() -> __m256i {
        // SAFETY: AVX2 is there, as for everything in this module.
        unsafe {
            let mut x = _mm256_set1_epi8(-128);
            core::arch::asm!("/* {0} */", inout(ymm_reg) x, options(pure, nomem, nostack, preserves_flags));
            x
        }
    }

    /// What `two_rows` does with x and y: x - y or y - x.
    #[inline(always)]
    fn signs(x: i8, y: i8) -> __m256i {
        unsafe { _mm256_set1_epi16(i16::from_le_bytes([x as u8, y as u8])) }
    }

    /// Adds the difference of x and y to 32 sums in two registers. x and y are rows of feature weights, which are stored with 128
    /// more than they are worth (so 128 itself is an empty row). Interleaving works within the 128-bit halves; the sums are
    /// kept in the order that this gives.
    #[inline(always)]
    unsafe fn two_rows(to: &mut [__m256i], x: __m256i, y: __m256i, signs: __m256i) {
        to[0] = _mm256_add_epi16(to[0], _mm256_maddubs_epi16(_mm256_unpacklo_epi8(x, y), signs));
        to[1] = _mm256_add_epi16(to[1], _mm256_maddubs_epi16(_mm256_unpackhi_epi8(x, y), signs));
    }

    #[inline(always)]
    pub fn upd<const A: usize, const S: usize>(dst: &mut Acc, src: &Acc, add: [&FtRow; A], sub: [&FtRow; S]) {
        let empty = empty();
        // SAFETY: every read and write stays inside rows and sums of L1 numbers.
        unsafe {
            for at in (0..L1).step_by(32) {
                let from = src.0.as_ptr().add(at) as *const __m256i;
                let mut v = [_mm256_load_si256(from), _mm256_load_si256(from.add(1))];
                let row = |r: &FtRow| _mm256_loadu_si256((r.as_ptr() as *const u8).add(at) as *const _);
                for i in 0..A.min(S) {
                    two_rows(&mut v, row(add[i]), row(sub[i]), signs(1, -1));
                }
                for a in &add[A.min(S)..] {
                    two_rows(&mut v, row(a), empty, signs(1, -1));
                }
                for s in &sub[A.min(S)..] {
                    two_rows(&mut v, row(s), empty, signs(-1, 1));
                }
                let to = dst.0.as_mut_ptr().add(at) as *mut __m256i;
                _mm256_store_si256(to, v[0]);
                _mm256_store_si256(to.add(1), v[1]);
            }
        }
    }

    /// Some registers at a time, so that a piece of the sums stays in them until all its rows are added.
    #[inline(always)]
    pub fn apply(acc: &mut Acc, to: &mut Acc, w: &[FtRow], add: &[usize], sub: &[usize]) {
        const REGS: usize = if L1 % 128 == 0 { 8 } else { 4 };
        let pairs = add.len().min(sub.len());
        // What is left over is all of one kind.
        let (rest, sign) = if add.len() > pairs { (&add[pairs..], signs(1, -1)) } else { (&sub[pairs..], signs(-1, 1)) };
        let empty = empty();
        // SAFETY: every read and write stays inside rows and sums of L1 numbers.
        unsafe {
            for at in (0..L1).step_by(16 * REGS) {
                let row = |f: usize, k: usize| _mm256_loadu_si256((w[f].as_ptr() as *const u8).add(at + 16 * k) as *const _);
                let mut v = [_mm256_setzero_si256(); REGS];
                for k in 0..REGS {
                    v[k] = _mm256_load_si256(acc.0.as_ptr().add(at + 16 * k) as *const _);
                }
                for (&a, &s) in add.iter().zip(sub) {
                    for k in (0..REGS).step_by(2) {
                        two_rows(&mut v[k..k + 2], row(a, k), row(s, k), signs(1, -1));
                    }
                }
                for &f in rest {
                    for k in (0..REGS).step_by(2) {
                        two_rows(&mut v[k..k + 2], row(f, k), empty, sign);
                    }
                }
                for k in 0..REGS {
                    _mm256_store_si256(acc.0.as_mut_ptr().add(at + 16 * k) as *mut _, v[k]);
                    _mm256_store_si256(to.0.as_mut_ptr().add(at + 16 * k) as *mut _, v[k]);
                }
            }
        }
    }

    /// The ends of both accumulators (side to move first) and what `rows` adds to them: from number `wide` on four rows at a time, whose
    /// weights are at most 63, before that two. Both lists go on with three empty rows.
    #[inline(always)]
    fn add_lists(n: &Net, acc: [&[i16; SW]; 2], rows: [&[u16]; 2], wide: usize, count: usize) -> Tail {
        let mut out = MaybeUninit::<Tail>::uninit();
        // SAFETY: at most three rows behind the first `count` are read; all numbers of rows are inside the table, whose
        // rows have SW bytes. All of `out` is written.
        unsafe {
            let to = out.as_mut_ptr() as *mut __m256i;
            for block in 0..SW / 64 {
                let mut v = [0, 1].map(|side: usize| [0, 1, 2, 3].map(|k| _mm256_loadu_si256((acc[side].as_ptr() as *const __m256i).add(4 * block + k))));
                let load = |side: usize, i: usize, k: usize| {
                    let r = *rows[side].get_unchecked(i) as usize;
                    _mm256_load_si256((n.state_w.as_ptr().add(r) as *const __m256i).add(2 * block + k))
                };
                let mut i = 0;
                while i < wide {
                    for side in 0..2 {
                        for k in 0..2 {
                            two_facts(&mut v[side][2 * k..], load(side, i, k), load(side, i + 1, k));
                        }
                    }
                    i += 2;
                }
                while i < count {
                    for side in 0..2 {
                        for k in 0..2 {
                            let two = |i: usize| _mm256_add_epi8(load(side, i, k), load(side, i + 1, k));
                            two_facts(&mut v[side][2 * k..], two(i), two(i + 2));
                        }
                    }
                    i += 4;
                }
                for side in 0..2 {
                    for k in 0..4 {
                        _mm256_store_si256(to.add(side * SW / 16 + 4 * block + k), v[side][k]);
                    }
                }
            }
            out.assume_init()
        }
    }

    /// Adds x + y, bytes with a sign, in the same way.
    #[inline(always)]
    unsafe fn two_facts(to: &mut [__m256i], x: __m256i, y: __m256i) {
        let ones = _mm256_set1_epi8(1);
        to[0] = _mm256_add_epi16(to[0], _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(x, y)));
        to[1] = _mm256_add_epi16(to[1], _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(x, y)));
    }

    #[cfg_attr(feature = "prof", inline(never))]
    #[cfg_attr(not(feature = "prof"), inline(always))]
    pub fn add_facts(n: &Net, acc: [&[i16; SW]; 2], rows: &mut Rows, us: usize) -> Tail {
        let count = rows.n;
        for list in rows.row.iter_mut() {
            for x in &mut list[count..count + 3] {
                *x = LAST_ROWS as u16;
            }
        }
        add_lists(n, acc, [&rows.row[us], &rows.row[us ^ 1]], if n.small { rows.wide } else { count }, count)
    }

    /// Row 0 is empty, and there are at most 30 others.
    #[inline(always)]
    pub fn add_rows(n: &Net, acc: [&[i16; SW]; 2], rows: [&[u16; 32]; 2], count: usize) -> Tail {
        add_lists(n, acc, [rows[0], rows[1]], count, count)
    }

    /// Two registers of 16-bit numbers as bytes, clamped to 0 .. 255; in assembly for the same reason as the wide `pack`:
    /// four needless instructions otherwise.
    #[inline(always)]
    unsafe fn pack(a: __m256i, b: __m256i) -> __m256i {
        let x;
        core::arch::asm!("vpackuswb {0}, {1}, {2}", out(ymm_reg) x, in(ymm_reg) a, in(ymm_reg) b, options(pure, nomem, nostack, preserves_flags));
        x
    }

    /// (v * v + 128) >> 8 with v = clamp(sum, 0, 255) for 32 sums, as bytes. The first packing clamps, the second one brings
    /// back together what is taken apart for the squares: mulhrs(v, 128 * v) = (128 * v * v + 2^14) >> 15.
    #[inline(always)]
    unsafe fn activate(a: __m256i, b: __m256i) -> __m256i {
        let v = pack(a, b);
        let square = |v: __m256i| _mm256_mulhrs_epi16(v, _mm256_slli_epi16::<7>(v));
        let zero = _mm256_setzero_si256();
        pack(square(_mm256_unpacklo_epi8(v, zero)), square(_mm256_unpackhi_epi8(v, zero)))
    }

    /// Adds the products of four neighbours each: x with half K of row R of the weights. VNNI does it in one instruction. It is written in
    /// assembly, because this code is compiled for processors without it and the compiler would refuse.
    #[inline(always)]
    unsafe fn products<const VNNI: bool, const K: usize, const R: usize>(mut sum: __m256i, x: __m256i, w: *const [i8; 64]) -> __m256i {
        if VNNI {
            // The instruction has two codes: as AVX-VNNI, and as a part of AVX-512 (the only one that processors of the years before know).
            #[cfg(not(all(target_feature = "avx512vnni", target_feature = "avx512vl")))]
            core::arch::asm!("{{vex}} vpdpbusd {0}, {1}, ymmword ptr [{2} + 64 * {3} + 32 * {4}]", inout(ymm_reg) sum, in(ymm_reg) x, in(reg) w, const R, const K, options(pure, readonly, nostack, preserves_flags));
            #[cfg(all(target_feature = "avx512vnni", target_feature = "avx512vl"))]
            core::arch::asm!("{{evex}} vpdpbusd {0}, {1}, ymmword ptr [{2} + 64 * {3} + 32 * {4}]", inout(ymm_reg) sum, in(ymm_reg) x, in(reg) w, const R, const K, options(pure, readonly, nostack, preserves_flags));
            return sum;
        }
        let w = _mm256_load_si256((w.add(R) as *const __m256i).add(K));
        _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1)))
    }

    /// For each rotation two registers of sums.
    type Parts = [[__m256i; 2]; 16];

    /// Blocks of 64 inputs on each side that come from the sums themselves, not from `tail`; to the last `RELATED` of them relations add something.
    const OWN: usize = (L1 - SW) / 64;
    const RELATED: usize = if RELW > SW { (RELW - SW) / 64 } else { 0 };

    /// Adds the inputs of `n` blocks, whose sums begin at `sums`, times KEEP rows of weights each. MORE: what stands at `more` is added to the sums first.
    #[inline(always)]
    unsafe fn add_blocks<const VNNI: bool, const MORE: bool>(part: &mut Parts, sums: *const i16, more: *const i16, w: *const [i8; 64], n: usize) {
        for block in 0..n {
            add_half::<VNNI, MORE, 0>(part, sums.add(64 * block), more.wrapping_add(64 * block), w.add(KEEP * block));
            add_half::<VNNI, MORE, 1>(part, sums.add(64 * block), more.wrapping_add(64 * block), w.add(KEEP * block));
        }
    }

    #[inline(always)]
    unsafe fn add_half<const VNNI: bool, const MORE: bool, const K: usize>(part: &mut Parts, sums: *const i16, more: *const i16, w: *const [i8; 64]) {
        let get = |o: usize| {
            let x = _mm256_loadu_si256(sums.add(32 * K + o) as *const _);
            if MORE { _mm256_add_epi16(x, _mm256_load_si256(more.add(32 * K + o) as *const _)) } else { x }
        };
        let x = activate(get(0), get(16));
        each_rotation!(R => part[R][K] = products::<VNNI, K, R>(part[R][K], x, w));
    }

    /// One sum for each rotation and each group of a block, all blocks together. `more`: see `second_layer` for AVX-512; it begins with neuron L1 - RELW.
    #[inline(always)]
    unsafe fn all_blocks<const VNNI: bool>(acc: [&[i16; L1]; 2], more: Option<[&Sum; 2]>, tail: &Tail, s: &Stack) -> Parts {
        const NONE: *const i16 = core::ptr::null();
        let mut part = [[_mm256_setzero_si256(); 2]; 16];
        for side in 0..2 {
            let (own, w) = (acc[side].as_ptr(), s.w2.as_ptr().add(side * KEEP * (BLOCKS / 2)));
            // (Loops of their own: asking in each block where its sums are cost 0.6% of BOJE's speed.)
            match more {
                Some(more) if RELATED > 0 => {
                    add_blocks::<VNNI, false>(&mut part, own, NONE, w, OWN - RELATED);
                    add_blocks::<VNNI, true>(&mut part, own.add(64 * (OWN - RELATED)), more[side].0.as_ptr(), w.add(KEEP * (OWN - RELATED)), RELATED);
                }
                _ => add_blocks::<VNNI, false>(&mut part, own, NONE, w, OWN),
            }
            // The last neurons are those of `tail`, which has everything already.
            add_blocks::<VNNI, false>(&mut part, tail.0[side].as_ptr(), NONE, w.add(KEEP * OWN), SW / 64);
        }
        if !VNNI {
            for e in s.extra.into_iter().flatten() {
                let (side, block) = (e.block / (BLOCKS / 2), e.block % (BLOCKS / 2));
                match more {
                    _ if block >= OWN => add_blocks::<false, false>(&mut part, &tail.0[side][64 * (block - OWN)], NONE, e.w.as_ptr(), 1),
                    Some(more) if block >= OWN - RELATED => add_blocks::<false, true>(&mut part, &acc[side][64 * block], &more[side].0[64 * (block - (OWN - RELATED))], e.w.as_ptr(), 1),
                    _ => add_blocks::<false, false>(&mut part, &acc[side][64 * block], NONE, e.w.as_ptr(), 1),
                }
            }
        }
        part
    }

    /// Lane (i + r) % 16 of the numbers goes to lane i.
    #[inline(always)]
    unsafe fn rotate(x: [__m256i; 2], r: usize) -> [__m256i; 2] {
        let lanes: [i32; 8] = core::array::from_fn(|i| ((i + r) % 8) as i32);
        let over: [i32; 8] = core::array::from_fn(|i| -((i + r % 8 >= 8) as i32));
        let (lanes, over) = (_mm256_loadu_si256(lanes.as_ptr() as *const _), _mm256_loadu_si256(over.as_ptr() as *const _));
        let a = _mm256_permutevar8x32_epi32(x[r / 8 % 2], lanes);
        let b = _mm256_permutevar8x32_epi32(x[(r / 8 + 1) % 2], lanes);
        [_mm256_blendv_epi8(a, b, over), _mm256_blendv_epi8(b, a, over)]
    }

    #[cfg_attr(feature = "prof", inline(never))]
    #[cfg_attr(not(feature = "prof"), inline(always))]
    pub fn second_layer(acc: [&[i16; L1]; 2], more: Option<[&Sum; 2]>, tail: &Tail, s: &Stack) -> i32 {
        // SAFETY: all reads stay inside the arrays.
        unsafe {
            let part = if s.vnni { all_blocks::<true>(acc, more, tail, s) } else { all_blocks::<false>(acc, more, tail, s) };
            let mut sum = part[0];
            each_rotation!(R => if R > 0 {
                let p = rotate(part[R], R);
                sum = [_mm256_add_epi32(sum[0], p[0]), _mm256_add_epi32(sum[1], p[1])];
            });
            let one = _mm256_set1_ps(1.0);
            let zero = _mm256_setzero_ps();
            let (mut clipped, mut square, mut t) = ([zero; 2], [zero; 2], [zero; 2]);
            for k in 0..2 {
                let y = _mm256_mul_ps(_mm256_cvtepi32_ps(sum[k]), _mm256_load_ps(s.s2.as_ptr().add(8 * k)));
                let y = _mm256_add_ps(y, _mm256_loadu_ps(s.b2.as_ptr().add(8 * k)));
                clipped[k] = _mm256_min_ps(_mm256_max_ps(y, zero), one);
                square[k] = _mm256_min_ps(_mm256_mul_ps(y, y), one);
            }
            if L3 > 0 {
                // The inputs as whole numbers, two in each lane; packing works within the halves of the registers.
                let whole = |x| _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(STEPS)));
                let two = |x: [__m256; 2]| _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(whole(x[0]), whole(x[1])));
                let x: [i32; 16] = core::mem::transmute([two(clipped), two(square)]);
                for l in s.third.iter() {
                    // Eight neurons at a time.
                    for k in 0..4 {
                        let mut sum = _mm256_setzero_si256();
                        for (x, w) in x.iter().zip(&l.twos) {
                            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_set1_epi32(*x), _mm256_loadu_si256(w.as_ptr().add(16 * k) as *const _)));
                        }
                        let sum = _mm256_mul_ps(_mm256_cvtepi32_ps(sum), _mm256_loadu_ps(l.unit.as_ptr().add(8 * k)));
                        let z = _mm256_add_ps(_mm256_loadu_ps(l.b.as_ptr().add(8 * k)), sum);
                        let z = _mm256_min_ps(_mm256_max_ps(z, zero), one);
                        t[k % 2] = _mm256_add_ps(t[k % 2], _mm256_mul_ps(z, _mm256_loadu_ps(l.out.as_ptr().add(8 * k))));
                    }
                }
            }
            for k in 0..2 {
                let low = _mm256_mul_ps(clipped[k], _mm256_loadu_ps(s.w4[0].as_ptr().add(8 * k)));
                t[k] = if L3 > 0 { _mm256_add_ps(t[k], low) } else { low };
                t[k] = _mm256_add_ps(t[k], _mm256_mul_ps(square[k], _mm256_loadu_ps(s.w4[1].as_ptr().add(8 * k))));
            }
            let t = _mm256_add_ps(t[0], t[1]);
            let t = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps::<1>(t));
            let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
            let t = _mm_cvtss_f32(t) + _mm_cvtss_f32(_mm_movehdup_ps(t));
            ((t + s.b4) * SCALE as f32) as i32
        }
    }
}

/// The routines of this build, whichever they are, against plain sums over the neurons in the order of the file: on random numbers, and on
/// the largest and smallest ones, where 8 and 16 bits overflow if anything does.
#[cfg(test)]
mod tests {
    use super::*;

    /// A number from -most - 1 to most; in every second set only the extremes and zero, or only one of the extremes.
    fn pick(rng: &mut Rng, set: usize, most: i32) -> i32 {
        match set % 4 {
            0 | 2 => rng.below(2 * most as usize + 2) as i32 - most - 1,
            1 => [-most - 1, -most, 0, most][rng.below(4)],
            _ => if set % 8 == 3 { most } else { -most - 1 },
        }
    }

    fn sums(mut next: impl FnMut() -> i32) -> Box<Acc> {
        Box::new(Acc(core::array::from_fn(|_| next() as i16)))
    }

    #[test]
    fn rows_are_added_and_taken_away() {
        if !DEEP {
            return;
        }
        let mut rng = Rng(7);
        for set in 0..64 {
            // By neuron of the file, and as `load_bytes` stores them.
            let file: Vec<Vec<i32>> = (0..64).map(|_| (0..L1).map(|_| pick(&mut rng, set, 127)).collect()).collect();
            let mut w: Vec<FtRow> = unsafe { vec![std::mem::zeroed(); 64] };
            for (r, f) in w.iter_mut().zip(&file) {
                let r = r.as_mut_ptr() as *mut u8;
                (0..L1).for_each(|p| unsafe { *r.add(in_rows(p)) = f[p] as u8 ^ if AVX2 { 128 } else { 0 } });
            }
            let old = sums(|| pick(&mut rng, set / 4, 32767));
            let check = |new: &Acc, add: &[usize], sub: &[usize]| for p in 0..L1 {
                let want = old.0[in_sums(p)] as i32 + add.iter().map(|&r| file[r][p]).sum::<i32>() - sub.iter().map(|&r| file[r][p]).sum::<i32>();
                assert_eq!(new.0[in_sums(p)], want as i16, "set {set}, neuron {p}, {} rows added, {} taken away", add.len(), sub.len());
            };
            let mut new = sums(|| 0);
            upd(&mut new, &old, [&w[1]], [&w[2]]);
            check(&new, &[1], &[2]);
            upd(&mut new, &old, [&w[3]], [&w[4], &w[5]]);
            check(&new, &[3], &[4, 5]);
            upd(&mut new, &old, [&w[6], &w[7]], [&w[8], &w[9]]);
            check(&new, &[6, 7], &[8, 9]);
            let (a, b) = (rng.below(33), rng.below(33));
            let list = |n: usize, from: usize| (from..from + n).collect::<Vec<_>>();
            for (add, sub) in [(list(a, 0), list(b, 32)), (list(a, 0), vec![]), (vec![], list(b, 32)), (list(a, 0), list(a, 32))] {
                let (mut kept, mut to) = (old.clone(), sums(|| 0));
                apply(&mut kept, &mut to, &w, &add, &sub);
                check(&kept, &add, &sub);
                check(&to, &add, &sub);
            }
        }
    }

    #[test]
    fn facts_are_added() {
        if SW == 0 {
            return;
        }
        let mut rng = Rng(8);
        let mut n: Box<Net> = zeroed_box();
        for set in 0..64 {
            // In the first half of the table any weights, behind it such as may be added in fours.
            let half = LAST_ROWS / 2;
            for r in 0..200 {
                n.state_w[r].0 = core::array::from_fn(|_| pick(&mut rng, set, 127) as i8);
                n.state_w[half + r].0 = core::array::from_fn(|_| pick(&mut rng, set, 63).max(-63) as i8);
            }
            n.small = set % 3 > 0;
            let acc = [0, 1].map(|_| core::array::from_fn(|_| pick(&mut rng, set / 4, 32767) as i16));
            let acc: [&[i16; SW]; 2] = [&acc[0], &acc[1]];
            let mut rows = Rows::new();
            rows.n = rng.below(facts::MOST - 3);
            rows.wide = if n.small { rng.below(rows.n / 2 + 1) * 2 } else { 0 };
            for side in 0..2 {
                for i in 0..rows.n {
                    rows.row[side][i] = (rng.below(200) + if n.small && i >= rows.wide { half } else { 0 }) as u16;
                }
            }
            let us = set / 2 % 2;
            // (Programs without facts do not use this one, and keep the rows in another order.)
            if FACTS != 0 {
                let want = add_facts_plain(&n, acc, &rows, us);
                assert!(add_facts(&n, acc, &mut rows, us).0 == want.0, "set {set}, {} rows, {} of them wide", rows.n, rows.wide);
            }
            // The attacked men of older networks: at most 30, behind them row 0, which is empty.
            n.state_w[0].0 = [0; SW];
            let count = rng.below(31);
            let list = [0, 1].map(|_| core::array::from_fn(|i| if i < count { rng.below(200) as u16 } else { 0 }));
            let got = add_rows(&n, acc, [&list[0], &list[1]], count);
            for side in 0..2 {
                for p in 0..SW {
                    let want = acc[side][in_sums(p)] as i32 + list[side].iter().map(|&r| n.state_w[r as usize].0[if WIDE { in_sums(p) } else { p }] as i32).sum::<i32>();
                    assert_eq!(got.0[side][in_sums(p)], want as i16, "set {set}, neuron {p}, {count} men");
                }
            }
        }
    }

    #[test]
    fn second_layer_is_exact() {
        if !DEEP {
            return;
        }
        let mut rng = Rng(9);
        let mut s: Box<Stack> = zeroed_box();
        for set in 0..400 {
            // Weights: any, extremes, all as large as can be; every fifth time pairs around the limit of 16 bits.
            s.w2.as_flattened_mut().iter_mut().for_each(|w| *w = pick(&mut rng, set, 127) as i8);
            if set % 5 == 0 {
                for pair in s.w2.as_flattened_mut().chunks_exact_mut(2) {
                    let (a, sign) = (rng.below(8) as i32 + 120, if rng.below(4) > 0 { 1 } else { -1 });
                    (pair[0], pair[1]) = ((sign * a) as i8, (sign * (PAIR - 3 + rng.below(7) as i32 - a)) as i8);
                }
            }
            // Sums: mostly beyond both ends of 0 .. 255, near its upper end, anywhere; or all inputs as large as can be.
            let mut acc = [0, 1].map(|_| match set / 5 % 4 {
                0 => sums(|| 255 + rng.below(3) as i32),
                1 => sums(|| rng.below(600) as i32 - 200),
                2 => sums(|| [i16::MIN as i32, -1, 0, 11, 12, 254, 255, 256, i16::MAX as i32][rng.below(9)]),
                _ => sums(|| pick(&mut rng, 0, 32767)),
            });
            let tail = Tail([0, 1].map(|side| acc[side].0[L1 - SW..].try_into().unwrap()));
            let mut want = [0i32; 16];
            for (row, w) in s.w2.iter().enumerate() {
                for p in 0..64 {
                    let (side, at) = ((row / KEEP * 64 + p) / L1, (row / KEEP * 64 + p) % L1);
                    let v = (acc[side].0[in_sums(at)] as i32).clamp(0, 255);
                    want[(p / 4 + 16 - row % KEEP) % 16] += (v * v + 128 >> 8) * w[p] as i32;
                }
            }
            // The ends of the sums must come from `tail`.
            if SW > 0 {
                acc.iter_mut().for_each(|a| a.0[L1 - SW..].fill(77));
            }
            // Without VNNI in every second set too, where the processor has it: its way must be right as well.
            s.vnni = has_vnni() && set % 2 == 0;
            s.extra = if AVX2 && !s.vnni { split(&mut s.w2) } else { None };
            assert!(s.w2.iter().flat_map(|w| w.chunks_exact(2)).all(|p| !AVX2 || s.vnni || (p[0] as i32 + p[1] as i32).abs() <= PAIR));
            // With these numbers behind it, only the sums that are expected give 0.
            (s.s2, s.w4) = ([1.0; 16], [[1.0; 16]; 2]);
            s.b2 = want.map(|x| -x as f32);
            let acc = [&acc[0].0, &acc[1].0];
            assert_eq!((second_layer(acc, None, &tail, &s), second_layer_plain(acc, &tail, &s)), (0, 0), "set {set}: {want:?}");
            // A sum that is wrong by 1 would be seen, as long as floats know every whole number.
            let i = rng.below(16);
            if want[i].abs() < 1 << 24 {
                s.b2[i] += if want[i] > 0 { 1.0 } else { -1.0 };
                assert!(second_layer(acc, None, &tail, &s) != 0 && second_layer_plain(acc, &tail, &s) != 0, "set {set}: blind for output {i}");
            }
            // The floats behind the sums: any numbers, the same bits. Results of millions show all 24 of them, so that another order of
            // the additions is seen.
            let mut r = |most: f32| (rng.below(2001) as f32 / 1000.0 - 1.0) * most;
            let large = if set % 2 == 0 { 3.0 } else { 3e4 };
            s.s2 = core::array::from_fn(|i| r(1.5) / want[i].abs().max(1) as f32);
            s.b2 = core::array::from_fn(|_| r(0.5));
            s.w4 = core::array::from_fn(|_| core::array::from_fn(|_| r(large)));
            s.b4 = r(large);
            for t in s.third.iter_mut() {
                // Any weights; or all of them as large as can be: with inputs of 1 the sums are then as large as they can get.
                let most = LARGEST as f32;
                t.twos.as_flattened_mut().iter_mut().for_each(|x| *x = match set % 7 { 0 => most, 1 => -most, _ => r(most) } as i16);
                t.unit = core::array::from_fn(|_| r(0.4) / (STEPS * most));
                t.b.iter_mut().for_each(|x| *x = r(0.4));
                t.out.iter_mut().for_each(|x| *x = r(large));
            }
            if set % 7 < 2 {
                s.b2 = [40.0; 16];
            }
            assert_eq!(second_layer(acc, None, &tail, &s), second_layer_plain(acc, &tail, &s), "set {set}");
            // The same sums in two parts, as with relations.
            let more = [0, 1].map(|_| Box::new(Sum(core::array::from_fn(|_| pick(&mut rng, set / 4, 32767) as i16))));
            let mut less = acc.map(|x| Box::new(*x));
            for (less, more) in less.iter_mut().zip(&more) {
                less[L1 - RELW..].iter_mut().zip(&more.0).for_each(|(a, &b)| *a = a.wrapping_sub(b));
            }
            assert_eq!(second_layer([&less[0], &less[1]], Some([&more[0], &more[1]]), &tail, &s), second_layer_plain(acc, &tail, &s), "set {set}, in two parts");
            s.third.iter_mut().for_each(|t| (t.twos, t.b, t.out) = ([[0; 64]; 16], [0.0; 32], [0.0; 32]));
            s.b4 = 0.0;
        }
    }

    /// Neurons may only go where they meet the same outputs, and the last ones, which have rows for the facts, only among themselves; so may
    /// those that see relations.
    #[test]
    fn neurons_keep_their_connections() {
        if !DEEP {
            return;
        }
        let mut rng = Rng(10);
        let size = L2 * 2 * L1;
        for most in [30, 90, 127] {
            let w: Vec<u8> = (0..2 * size).map(|_| pick(&mut rng, 0, most) as i8 as u8).collect();
            let to = places(&w.chunks_exact(size).collect::<Vec<_>>(), true);
            let mut seen = to.clone();
            seen.sort();
            assert!(seen.into_iter().eq(0..L1));
            for (j, &p) in to.iter().enumerate() {
                let related = |j: usize| j >= L1 - RELW;
                assert!(p / 4 % 16 == j / 4 % 16 && (p < L1 - SW || p / 64 == j / 64) && related(p) == related(j), "{j} goes to {p}");
            }
        }
    }
}
