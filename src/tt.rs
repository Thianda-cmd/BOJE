//! Transposition table: 10-byte entries, three to a 32-byte cluster. Fields are
//! relaxed atomics; a torn entry is harmless because moves are re-validated. What
//! an entry holds, which one stays and which one has to go follow Stockfish's table,
//! the order of the fields and the age that of Reckless.

use crate::hce::{KNOWN, MOST};
use crate::rel::RELW;
use crate::types::*;
use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::sync::atomic::{AtomicI16, AtomicU16, AtomicU8, Ordering::Relaxed};

pub const NONE: u8 = 0;
pub const UPPER: u8 = 1;
pub const LOWER: u8 = 2;
pub const EXACT: u8 = 3;

/// The value of a cheap look (only networks with relations have one) is kept so much further from zero, where no other value lies.
/// Mark and value are one number, so threads that write into the same cluster at the same time cannot part them.
const CHEAP: i32 = MOST + 1;
const _: () = assert!(CHEAP + KNOWN < -NO_EVAL && -NO_EVAL < 1 << 15);

#[inline(always)]
pub fn mark(cheap: i32) -> i32 {
    cheap + if cheap < 0 { -CHEAP } else { CHEAP }
}

/// The value without its mark, and whether it had one: then it is only a cheap look.
#[inline(always)]
pub fn unmark(raw: i32) -> (i32, bool) {
    if RELW > 0 {
        let far = raw.abs() - CHEAP;
        if (far as u32) < KNOWN as u32 {
            return (if raw < 0 { -far } else { far }, true);
        }
    }
    (raw, false)
}

#[repr(C)]
struct Entry {
    key: AtomicU16,
    mv: AtomicU16,
    score: AtomicI16,
    eval: AtomicI16,
    /// depth + 1, 0 = empty slot
    depth: AtomicU8,
    /// age << 3 | pv << 2 | bound
    meta: AtomicU8,
}

#[repr(C, align(32))]
struct Cluster {
    e: [Entry; 3],
    _pad: [u8; 2],
}

#[derive(Clone, Copy)]
pub struct Hit {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: u8,
    pub pv: bool,
}

pub struct TT {
    ptr: *mut Cluster,
    n: usize,
    age: AtomicU8,
}

unsafe impl Send for TT {}
unsafe impl Sync for TT {}

impl Drop for TT {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr as *mut u8, Self::layout(self.n)) }
    }
}

impl TT {
    fn layout(n: usize) -> Layout {
        Layout::from_size_align(n * std::mem::size_of::<Cluster>(), 64).unwrap()
    }

    pub fn new(mb: usize) -> TT {
        TT::with_bytes(mb.max(1) << 20)
    }

    pub fn with_bytes(bytes: usize) -> TT {
        let mut n = (bytes / std::mem::size_of::<Cluster>()).max(1024);
        let mut ptr = unsafe { alloc_zeroed(Self::layout(n)) } as *mut Cluster;
        // Less than was asked for is better than no engine.
        while ptr.is_null() && n > 1024 {
            n /= 2;
            ptr = unsafe { alloc_zeroed(Self::layout(n)) } as *mut Cluster;
        }
        if ptr.is_null() {
            handle_alloc_error(Self::layout(n));
        }
        let t = TT { ptr, n, age: AtomicU8::new(0) };
        // The system hands out new memory only when it is touched. Better now than while a clock runs:
        // the first search with 256 MB was a quarter slower.
        t.clear();
        t
    }

    pub fn clear(&self) {
        unsafe { std::ptr::write_bytes(self.ptr as *mut u8, 0, self.n * std::mem::size_of::<Cluster>()) };
        self.age.store(0, Relaxed);
    }

    pub fn new_search(&self) {
        self.age.store((self.age.load(Relaxed) + 1) & 31, Relaxed);
    }

    /// The place of a key; positions with the same place and the same lowest 16 bits are one and the same for the table.
    #[inline(always)]
    pub fn slot(&self, key: u64) -> usize {
        ((key as u128 * self.n as u128) >> 64) as usize
    }

    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::*;
            _mm_prefetch(self.ptr.add(self.slot(key)) as *const i8, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<Hit> {
        let c = unsafe { &*self.ptr.add(self.slot(key)) };
        for e in &c.e {
            let d = e.depth.load(Relaxed);
            if d != 0 && e.key.load(Relaxed) == key as u16 {
                let m = e.meta.load(Relaxed);
                return Some(Hit {
                    mv: Move(e.mv.load(Relaxed)),
                    score: e.score.load(Relaxed) as i32,
                    eval: e.eval.load(Relaxed) as i32,
                    depth: d as i32 - 1,
                    bound: m & 3,
                    pv: m & 4 != 0,
                });
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, key: u64, mv: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool) {
        let c = unsafe { &*self.ptr.add(self.slot(key)) };
        let age = self.age.load(Relaxed);
        let k = key as u16;
        let mut pick = 0;
        let mut worst = i32::MAX;
        for (i, e) in c.e.iter().enumerate() {
            let d = e.depth.load(Relaxed);
            if d == 0 || e.key.load(Relaxed) == k {
                pick = i;
                break;
            }
            let old = (32 + age - (e.meta.load(Relaxed) >> 3)) & 31;
            let worth = d as i32 - 8 * old as i32;
            if worth < worst {
                worst = worth;
                pick = i;
            }
        }
        let e = &c.e[pick];
        let d = e.depth.load(Relaxed);
        let same = d != 0 && e.key.load(Relaxed) == k;
        if mv.is_some() || !same {
            e.mv.store(mv.0, Relaxed);
        }
        if !same
            || bound == EXACT
            || depth + 4 + 2 * pv as i32 > d as i32 - 1
            || e.meta.load(Relaxed) >> 3 != age
        {
            e.key.store(k, Relaxed);
            e.score.store(score as i16, Relaxed);
            e.eval.store(eval as i16, Relaxed);
            e.depth.store((depth + 1).clamp(1, 255) as u8, Relaxed);
            e.meta.store(age << 3 | (pv as u8) << 2 | bound, Relaxed);
        }
    }

    /// The full look has been taken: its value instead of the cheap one.
    pub fn full_look(&self, key: u64, eval: i32) {
        let c = unsafe { &*self.ptr.add(self.slot(key)) };
        if let Some(e) = c.e.iter().find(|e| e.depth.load(Relaxed) != 0 && e.key.load(Relaxed) == key as u16) {
            e.eval.store(eval as i16, Relaxed);
        }
    }

    /// Occupancy in permille, sampled.
    pub fn hashfull(&self) -> usize {
        let age = self.age.load(Relaxed);
        let n = 1000.min(self.n);
        let mut used = 0;
        for i in 0..n {
            let c = unsafe { &*self.ptr.add(i) };
            used += c
                .e
                .iter()
                .filter(|e| e.depth.load(Relaxed) != 0 && e.meta.load(Relaxed) >> 3 == age)
                .count();
        }
        used * 1000 / (3 * n)
    }
}
