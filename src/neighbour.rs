//! Does this thread have its processor core to itself?
//!
//! Two logical processors share each core. While one of them waits for memory, the other one can
//! use the core. So a thread beside a busy neighbour should not fill its waiting time with work
//! that may be in vain, and a thread beside an idle one should. Measured on a processor of the
//! Zen 4 family: work ahead makes the search about 2% faster beside an idle neighbour and 2%
//! slower beside a busy one. It changes only when work is done, never a result.

/// Blocks of 1,024 nodes between two looks, about 10 ms. A look takes 8 microseconds.
const EVERY: u32 = 16;
/// Work ahead pays if the neighbour is idle for more than this share of the time.
#[cfg(all(windows, target_arch = "x86_64"))]
const IDLE: f64 = 0.5;

pub struct Core {
    /// The neighbour was mostly idle when this thread last looked. Where that cannot be seen: no.
    pub alone: bool,
    /// For tests: answers to give one after the other instead of looking, as 64 bits.
    pub pretend: Option<u64>,
    blocks: u32,
    #[cfg(all(windows, target_arch = "x86_64"))]
    before: system::Idle,
}

impl Core {
    /// BOJE_AHEAD=always, never or mixed replaces the look, for measurements and for the runs that
    /// show the compiler which parts of the program are used often.
    pub fn new() -> Core {
        #[cfg(not(target_arch = "wasm32"))]
        let pretend = match std::env::var("BOJE_AHEAD").as_deref() {
            Ok("always") => Some(!0),
            Ok("never") => Some(0),
            Ok("mixed") => Some(0x5a3c_96f0_1e87_d24b),
            _ => None,
        };
        #[cfg(target_arch = "wasm32")]
        let pretend = None;
        Core {
            alone: pretend == Some(!0),
            pretend,
            blocks: 0,
            #[cfg(all(windows, target_arch = "x86_64"))]
            before: system::Idle::NEVER,
        }
    }

    /// To be called for each block of 1,024 nodes.
    #[cold]
    pub fn block(&mut self) {
        self.blocks = self.blocks.wrapping_add(1);
        if let Some(bits) = self.pretend {
            self.alone = bits >> (self.blocks % 64) & 1 != 0;
        } else if self.blocks % EVERY == 0 {
            #[cfg(all(windows, target_arch = "x86_64"))]
            if let Some(share) = self.before.share() {
                self.alone = share > IDLE;
            }
        }
    }
}

impl Default for Core {
    fn default() -> Core {
        Core::new()
    }
}

/// Windows counts for how many cycles each logical processor has been idle.
#[cfg(all(windows, target_arch = "x86_64"))]
mod system {
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    extern "system" {
        fn QueryIdleProcessorCycleTime(bytes: *mut u32, cycles: *mut u64) -> i32;
        fn GetCurrentProcessorNumber() -> u32;
        fn GetLogicalProcessorInformation(list: *mut Entry, bytes: *mut u32) -> i32;
    }

    /// SYSTEM_LOGICAL_PROCESSOR_INFORMATION; `kind` 0 is a core, `mask` its logical processors.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Entry {
        mask: u64,
        kind: u32,
        rest: [u64; 2],
    }

    /// In the list of `others`: not known.
    const NOT_KNOWN: u8 = 255;

    /// For each logical processor the one it shares its core with, or itself if there is none.
    fn others() -> &'static [u8; 64] {
        static OTHERS: OnceLock<[u8; 64]> = OnceLock::new();
        OTHERS.get_or_init(|| {
            let mut list = [Entry { mask: 0, kind: !0, rest: [0; 2] }; 512];
            let mut bytes = std::mem::size_of_val(&list) as u32;
            // SAFETY: Windows writes at most `bytes` bytes, whole entries of this layout.
            let known = unsafe { GetLogicalProcessorInformation(list.as_mut_ptr(), &mut bytes) } != 0;
            std::array::from_fn(|me| match list.iter().find(|e| e.kind == 0 && e.mask >> me & 1 != 0) {
                Some(core) if known => {
                    let mates = core.mask & !(1 << me);
                    if mates == 0 { me as u8 } else { mates.trailing_zeros() as u8 }
                }
                _ => NOT_KNOWN,
            })
        })
    }

    pub struct Idle {
        cycles: [u64; 64],
        time: u64,
    }

    impl Idle {
        pub const NEVER: Idle = Idle { cycles: [0; 64], time: 0 };

        /// Idle share of this thread's neighbour since the last call; 1 for a core with one
        /// logical processor. None at the first call and if Windows does not tell.
        pub fn share(&mut self) -> Option<f64> {
            let mut now = Idle::NEVER;
            let mut bytes = 512;
            // SAFETY: Windows writes at most `bytes` bytes, one number for each processor of
            // this thread's group, which has at most 64. The time stamp counter is always there.
            let (known, me) = unsafe {
                now.time = std::arch::x86_64::_rdtsc();
                (QueryIdleProcessorCycleTime(&mut bytes, now.cycles.as_mut_ptr()) != 0, GetCurrentProcessorNumber() as usize % 64)
            };
            let before = std::mem::replace(self, now);
            let other = others()[me];
            if other == me as u8 {
                return Some(1.0);
            }
            let time = self.time.wrapping_sub(before.time);
            if !known || before.time == 0 || time == 0 || other == NOT_KNOWN {
                return None;
            }
            Some(self.cycles[other as usize].wrapping_sub(before.cycles[other as usize]) as f64 / time as f64)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// While this test works, its own processor cannot have been idle. (Not every time: the
        /// thread may be moved or interrupted between two questions.)
        #[test]
        fn a_working_processor_is_not_idle() {
            let mut idle = Idle::NEVER;
            assert!(idle.share().is_none_or(|x| x == 1.0));
            let mut least = f64::MAX;
            for _ in 0..50 {
                let (from, t) = (idle.cycles, idle.time);
                let start = std::time::Instant::now();
                while start.elapsed().as_micros() < 1000 {
                    std::hint::spin_loop();
                }
                if idle.share().is_none() {
                    return; // Windows does not tell.
                }
                // SAFETY: only asks for a number.
                let me = unsafe { GetCurrentProcessorNumber() } as usize % 64;
                least = least.min((idle.cycles[me] - from[me]) as f64 / (idle.time - t) as f64);
            }
            assert!(least < 0.1, "{least}");
            for (me, &other) in others().iter().enumerate().filter(|x| *x.1 != NOT_KNOWN) {
                assert_eq!(others()[other as usize] as usize, me);
            }
        }
    }
}
