//! Networks for the tests of the relations: the embedded one with relation rows behind it that are made up here, so that no other
//! file is needed. The program must have been built for relations: with a network that has some, or with BOJE_RELW.
#![allow(dead_code)]
use boje_core::nnue::{self, Net};
use boje_core::rel::{CONTACT, PAIRS, PPAIR, RELW, SQUARES};
use boje_core::types::Rng;

pub const CONTACTS: [(u32, usize); 2] = [(CONTACT, 9216), (PPAIR, 2304)];
pub const TRUE_PAIRS: [(u32, usize); 2] = [(PAIRS, 20 * SQUARES), (PPAIR, 2304)];

fn number(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}

/// The network that this program has been built with, without its relations; None if the program does not know any.
pub fn ordinary() -> Option<Vec<u8>> {
    without_relations().filter(|_| RELW > 0)
}

pub fn without_relations() -> Option<Vec<u8>> {
    let b = std::fs::read(env!("BOJE_NET_FILE")).unwrap_or_default();
    let b = match b.windows(8).rposition(|x| x == b"BOJEREL1" || x == b"BOJEREL2") {
        Some(end) => b[..end].to_vec(),
        None => b,
    };
    (b.starts_with(b"BOJENET3") && nnue::FACTS != 0).then_some(b)
}

/// The last layers of a network file of format 3: its end.
pub fn last_layers(b: &[u8]) -> &[u8] {
    let (l1, sets, l2, l3) = (number(b, 8), number(b, 16), number(b, 100), number(b, 104));
    &b[b.len() - sets * (l2 * 2 * l1 + 4 * (4 * l2 + 1 + l3 * (2 * l2 + 2)))..]
}

/// `b` with relations whose weights are whole numbers from -most to most (0: rows without weight) in the cells for which this program has rows, and with its
/// own last layers for the cheap look, if asked.
pub fn related(b: &[u8], families: &[(u32, usize)], most: usize, cheap: bool, rng: &mut Rng) -> Vec<u8> {
    let l1 = number(b, 8);
    let mut f = b.to_vec();
    f.extend(b"BOJEREL1");
    f.extend((l1 as u32).to_le_bytes());
    f.extend((families.len() as u32).to_le_bytes());
    for x in families {
        f.extend(x.0.to_le_bytes());
        f.extend((x.1 as u32).to_le_bytes());
    }
    let n = families.iter().map(|x| x.1 * l1).sum::<usize>();
    let start = f.len();
    f.resize(start + n, 0);
    if most > 0 {
        for x in f[start..].chunks_mut(8) {
            // Eight numbers from one draw: 70 million of them are needed for pairs.
            for (x, r) in x.iter_mut().zip(rng.next().to_le_bytes()) {
                *x = (r as usize % (2 * most + 1)) as u8;
                *x = x.wrapping_sub(most as u8);
            }
        }
        f[start..].chunks_mut(l1).for_each(|r| r[..l1 - RELW].fill(0));
    }
    if cheap {
        f.extend(b"BOJEFST1");
        f.extend(last_layers(b));
    }
    f
}

/// The same network in the short form of the file: rows without the zeros of the cells that see no relations.
pub fn shortened(b: &[u8]) -> Vec<u8> {
    let at = b.windows(8).rposition(|x| x == b"BOJEREL1").unwrap();
    let (l1, families) = (number(b, at + 8), number(b, at + 12));
    let (head, rows) = (at + 16 + 8 * families, (0..families).map(|i| number(b, at + 20 + 8 * i)).sum::<usize>());
    let mut f = [&b[..at], b"BOJEREL2", &b[at + 8..head], &(RELW as u32).to_le_bytes()].concat();
    b[head..head + rows * l1].chunks(l1).for_each(|r| {
        assert!(r[..l1 - RELW].iter().all(|&x| x == 0));
        f.extend(&r[l1 - RELW..]);
    });
    f.extend(&b[head + rows * l1..]);
    f
}

/// The same file with one fault, which the tests have to notice (BOJE_SPOIL=1): a rook that protects a knight on b1, or a man that protects a pawn.
pub fn spoiled(b: &[u8]) -> Vec<u8> {
    let mut f = b.to_vec();
    let at = f.windows(8).rposition(|x| x == b"BOJEREL1").unwrap();
    let (l1, families, first) = (number(&f, at + 8), number(&f, at + 12), number(&f, at + 16));
    let rows = if first == PAIRS as usize { 0..SQUARES } else { (64 + 1) * 12 + 3..(64 + 1) * 12 + 4 };
    f[at + 16 + 8 * families..][rows.start * l1..rows.end * l1].chunks_mut(l1).for_each(|r| r[l1 - RELW..].iter_mut().for_each(|x| *x ^= 8));
    f
}

pub fn load(b: &[u8]) -> &'static Net {
    nnue::load_whole(b).unwrap_or_else(|e| panic!("{e}"))
}

/// A network that several tests of one run use, made only once: it stays in memory until the end, and with true pairs it takes 200 MB.
pub fn kept(name: String, make: impl FnOnce() -> Vec<u8>) -> &'static Net {
    static ALL: std::sync::Mutex<Vec<(String, &'static Net)>> = std::sync::Mutex::new(Vec::new());
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(x) = all.iter().find(|x| x.0 == name) {
        return x.1;
    }
    let n = load(&make());
    all.push((name, n));
    n
}

/// The searches need more than the two megabytes of stack that a test's thread has.
pub fn with_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new().stack_size(32 << 20).spawn(f).unwrap().join().unwrap();
}
