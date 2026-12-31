//! One copy of the pairs' rows for all copies of BOJE that run at the same time (Windows; elsewhere every program makes its own).
//!
//! These rows take 62 MB, a few of which are busy all the time. If sixteen games run at once, sixteen copies of the same busy rows fight for one
//! cache. Here the first program that needs a table makes it in memory that has a name, and says as the last thing that it is ready. The others
//! find it by its name and may only read it. When the last of them has ended, the table is gone; nothing stays behind.
//!
//! The name is a checksum of what the table is made from, the network's rows in the very order in which this program stores them: so another network has
//! another name, and so has a program for another kind of processor if it stores rows in another way. The code that lays the rows out is part of the
//! name too (`CODE`): two versions of BOJE that play each other must never read each other's table, if one of them has another order. The table
//! carries a checksum of itself, which every program works out again before it believes it. Whatever goes wrong, a program makes its own table, as it
//! did before, and `Rel::about` says what it has. BOJE_SHARE=no: always its own; matches that say how strong a version is need that on both
//! sides, or the newer one gets a gift that a single game does not have. Public idea: Stockfish shares its network since version 18 (its
//! announcement of January 2026); written here from Microsoft's description of `CreateFileMapping`.

use crate::rel::{Row, RELW};

/// A number that changes with every change of the code that lays the rows out. The compiler works it out, so nobody has to remember anything, and nothing of
/// the texts gets into the program.
const CODE: u64 = checksum(include_bytes!("rel.rs"), checksum(include_bytes!("folded.rs"), checksum(include_bytes!("shared.rs"), 0xCBF2_9CE4_8422_2325)));

const fn checksum(text: &[u8], mut x: u64) -> u64 {
    let mut i = 0;
    while i < text.len() {
        x = (x ^ text[i] as u64).wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    x
}

/// A checksum of 64 bits: four sums side by side, eight bytes a step.
pub struct Sum([u64; 4], u64);
impl Sum {
    pub fn new() -> Sum {
        Sum([0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9 ^ RELW as u64, CODE], 0)
    }
    pub fn add(&mut self, b: &[u8]) {
        let (blocks, rest) = b.as_chunks::<32>();
        let mut last = [0; 32];
        last[..rest.len()].copy_from_slice(rest);
        for x in blocks.iter().chain([&last]) {
            for (s, w) in self.0.iter_mut().zip(x.as_chunks::<8>().0) {
                *s = (*s ^ u64::from_le_bytes(*w)).wrapping_mul(0x9FB2_1C65_1E98_DF25).rotate_left(29);
            }
        }
        self.1 = self.1.wrapping_add(b.len() as u64);
    }
    pub fn end(self) -> u64 {
        let x = self.0.iter().fold(self.1, |x, &s| (x ^ s).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(31));
        x ^ x >> 32
    }
}

impl Default for Sum {
    fn default() -> Self {
        Self::new()
    }
}

/// What a program says of its table.
pub const OWN: &str = "";
pub const MADE: &str = ", the table for all copies of BOJE made here";
pub const FOUND: &str = ", the table for all copies of BOJE found ready";

/// The table with this checksum of its sources: the one for all copies, or one that `make` has made for this program alone; and which of these it is. It has
/// `n` rows and is never given back: networks live until the program ends.
pub fn table(_key: u64, _n: usize, make: impl FnOnce() -> Vec<Row>) -> (&'static [Row], &'static str) {
    #[cfg(all(windows, target_pointer_width = "64"))]
    if RELW > 0 && std::env::var("BOJE_SHARE").as_deref() != Ok("no") {
        return named::table(_key, _n, make);
    }
    own(make)
}

/// A table for this program alone.
fn own(make: impl FnOnce() -> Vec<Row>) -> (&'static [Row], &'static str) {
    let rows: &'static [Row] = make().leak();
    (rows, OWN)
}

#[cfg(all(windows, target_pointer_width = "64"))]
mod named {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering::*};

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(file: isize, rights: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> isize;
        fn MapViewOfFile(map: isize, access: u32, high: u32, low: u32, bytes: usize) -> *mut c_void;
        fn UnmapViewOfFile(at: *const c_void) -> i32;
        fn VirtualProtect(at: *mut c_void, bytes: usize, new: u32, old: *mut u32) -> i32;
        fn CloseHandle(h: isize) -> i32;
        fn GetLastError() -> u32;
        fn SetLastError(error: u32);
    }

    const PAGE: usize = 4096;
    /// Before the rows: this, and a bit for each page of rows that is not all zeros (the others are never touched, so nobody pays for them).
    #[repr(C)]
    pub(super) struct Head {
        ready: AtomicU64,
        rows: u64,
        sum: u64,
        used: [u64; 1021],
    }
    const HEAD: usize = std::mem::size_of::<Head>();
    const _: () = assert!(HEAD == 2 * PAGE);
    const READY: u64 = 0x424F_4A45_2052_4F57;

    /// The bytes of page i of a table.
    fn page(b: &[u8], i: usize) -> &[u8] {
        &b[i * PAGE..b.len().min((i + 1) * PAGE)]
    }

    fn sum(b: &[u8], used: &[u64; 1021]) -> u64 {
        let mut s = Sum::new();
        (0..b.len().div_ceil(PAGE)).filter(|&i| used[i / 64] >> (i % 64) & 1 != 0).for_each(|i| s.add(page(b, i)));
        s.end()
    }

    /// The bytes behind the head.
    unsafe fn body(head: *const Head, bytes: usize) -> &'static [u8] {
        std::slice::from_raw_parts((head as *const u8).add(HEAD), bytes)
    }

    pub(super) fn name(key: u64) -> Vec<u16> {
        format!("Local\\BOJE-pairs-{key:016x}\0").encode_utf16().collect()
    }

    pub(super) fn table(key: u64, n: usize, make: impl FnOnce() -> Vec<Row>) -> (&'static [Row], &'static str) {
        let bytes = n * std::mem::size_of::<Row>();
        if bytes.div_ceil(PAGE) > 1021 * 64 {
            return own(make);
        }
        let all = HEAD + bytes;
        // SAFETY: the views have `all` bytes; rows are plain bytes and aligned (a view begins a page); the maker writes before it says "ready", the
        // others read behind that word.
        unsafe {
            // No file behind it; to be read and written by the maker. The handle stays open: with the last one the table goes. (Nothing may come between
            // the call and the question whether the name was there already, not even giving back the text of the name.)
            let name = name(key);
            SetLastError(0);
            let map = CreateFileMappingW(-1, std::ptr::null(), 4, (all >> 32) as u32, all as u32, name.as_ptr());
            let first = GetLastError() != 183;
            if map == 0 {
                return own(make);
            }
            let head = MapViewOfFile(map, if first { 2 } else { 4 }, 0, 0, all) as *mut Head;
            if head.is_null() {
                CloseHandle(map);
                return own(make);
            }
            let rows = (head as *const u8).add(HEAD) as *const Row;
            if first {
                let made = make();
                assert_eq!(made.len(), n);
                let from = std::slice::from_raw_parts(made.as_ptr() as *const u8, bytes);
                for i in 0..bytes.div_ceil(PAGE) {
                    let p = page(from, i);
                    if p.iter().any(|&x| x != 0) {
                        std::ptr::copy_nonoverlapping(p.as_ptr(), (head as *mut u8).add(HEAD + i * PAGE), p.len());
                        (*head).used[i / 64] |= 1 << (i % 64);
                    }
                }
                ((*head).rows, (*head).sum) = (n as u64, sum(from, &(*head).used));
                (*head).ready.store(READY, Release);
                // From now on nobody writes here, this program neither.
                let mut old = 0;
                VirtualProtect(head as *mut c_void, all, 2, &mut old);
                return (std::slice::from_raw_parts(rows, n), MADE);
            }
            // Somebody else is making it, or has made it. That takes a third of a second, on a full computer and below normal priority up to two; who has
            // waited for eight has met a program that has died.
            let t = std::time::Instant::now();
            while (*head).ready.load(Acquire) != READY && t.elapsed().as_secs() < 8 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if (*head).ready.load(Acquire) == READY && (*head).rows == n as u64 && sum(body(head, bytes), &(*head).used) == (*head).sum {
                return (std::slice::from_raw_parts(rows, n), FOUND);
            }
            UnmapViewOfFile(head as *const c_void);
            CloseHandle(map);
            own(make)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::types::Rng;

        fn some(rng: &mut Rng, n: usize) -> Vec<Row> {
            // Most pages are empty, as in the real table.
            (0..n).map(|i| Row(std::array::from_fn(|_| if i / 64 % 3 == 0 { rng.below(256) as u8 } else { 0 }))).collect()
        }

        /// The second one finds the table of the first and does not make it again; another key has another table; a table that has been changed, that
        /// has another length, or that never gets ready is not believed.
        #[test]
        fn found_or_refused() {
            if RELW == 0 {
                return;
            }
            let mut rng = Rng(crate::util::Clock::now().ms().to_bits() | 1);
            let key = rng.next() ^ (std::process::id() as u64) << 32;
            let (a, b) = (some(&mut rng, 3000), some(&mut rng, 3000));
            let (one, what) = table(key, 3000, || a.clone());
            assert!(one == &a[..] && what == MADE);
            assert!(table(key, 3000, || panic!("made twice")) == (&a[..], FOUND));
            assert!(table(key ^ 1, 3000, || b.clone()) == (&b[..], MADE) && one == &a[..]);
            // Another length under the same name.
            assert!(table(key, 2000, || b[..2000].to_vec()) == (&b[..2000], OWN));
            // One byte is not what it was.
            let at = one.as_ptr() as *mut u8;
            let mut old = 0;
            // SAFETY: a byte of this program's own view, made writable before.
            unsafe {
                assert!(VirtualProtect(at as *mut c_void, 1, 4, &mut old) != 0);
                *at ^= 1;
            }
            assert!(table(key, 3000, || b.clone()) == (&b[..], OWN), "a damaged table was believed");
            // Its maker has died before it was ready.
            let n = name(key ^ 2);
            // SAFETY: only a name with empty memory behind it.
            let dead = unsafe { CreateFileMappingW(-1, std::ptr::null(), 4, 0, (HEAD + 3000 * std::mem::size_of::<Row>()) as u32, n.as_ptr()) };
            assert!(dead != 0 && table(key ^ 2, 3000, || b.clone()) == (&b[..], OWN));
        }
    }
}
