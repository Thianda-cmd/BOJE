//! Small helpers.

use std::alloc::{alloc_zeroed, handle_alloc_error, Layout};

/// Allocate a large struct directly on the heap, zero-filled. Only for plain
/// integer data, where all-zero bytes are a valid value.
pub fn zeroed_box<T>() -> Box<T> {
    unsafe {
        let l = Layout::new::<T>();
        let p = alloc_zeroed(l) as *mut T;
        if p.is_null() {
            handle_alloc_error(l);
        }
        Box::from_raw(p)
    }
}

/// Run long jobs below normal priority, so the computer stays responsive.
pub fn be_nice() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetPriorityClass(process: isize, class: u32) -> i32;
        }
        const BELOW_NORMAL: u32 = 0x4000;
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL);
    }
}

/// Processor time used by the current thread in seconds. Unlike the clock it is
/// barely affected by other programs. Falls back to the clock elsewhere.
pub fn thread_seconds() -> f64 {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn GetThreadTimes(t: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
        }
        let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
        if GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) != 0 {
            return (k + u) as f64 * 1e-7;
        }
    }
    use std::sync::OnceLock;
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64()
}

/// A stopwatch that also works in WebAssembly, where the page supplies the time.
#[derive(Clone, Copy)]
pub struct Clock(#[cfg(not(target_arch = "wasm32"))] std::time::Instant, #[cfg(target_arch = "wasm32")] f64);

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "page")]
extern "C" {
    fn boje_now_ms() -> f64;
}

impl Clock {
    pub fn now() -> Clock {
        #[cfg(not(target_arch = "wasm32"))]
        return Clock(std::time::Instant::now());
        #[cfg(target_arch = "wasm32")]
        return Clock(unsafe { boje_now_ms() });
    }
    /// Milliseconds since the stopwatch was started.
    pub fn ms(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        return self.0.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        return unsafe { boje_now_ms() } - self.0;
    }
}
