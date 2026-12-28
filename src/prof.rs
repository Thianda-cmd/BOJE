//! Tiny sampling profiler (feature `prof`, Windows only). A second thread stops
//! the benchmark thread every millisecond, notes where it is, and afterwards
//! asks dbghelp.dll which source line that was.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn OpenThread(access: u32, inherit: i32, id: u32) -> isize;
    fn SuspendThread(t: isize) -> u32;
    fn ResumeThread(t: isize) -> u32;
    fn GetThreadContext(t: isize, c: *mut Context) -> i32;
    fn GetCurrentProcess() -> isize;
    fn GetModuleHandleW(n: *const u16) -> u64;
    fn GetLastError() -> u32;
}
#[link(name = "dbghelp")]
extern "system" {
    fn SymSetOptions(o: u32) -> u32;
    fn SymInitialize(p: isize, path: *const i8, invade: i32) -> i32;
    fn SymLoadModuleEx(p: isize, f: isize, image: *const i8, name: *const i8, base: u64, size: u32, d: *const c_void, flags: u32) -> u64;
    fn SymGetLineFromAddr64(p: isize, a: u64, d: *mut u32, l: *mut Line) -> i32;
    fn SymFromAddr(p: isize, a: u64, d: *mut u64, s: *mut Symbol) -> i32;
}
#[link(name = "winmm")]
extern "system" {
    fn timeBeginPeriod(ms: u32) -> u32;
}

#[repr(C, align(16))]
struct Context([u8; 1232]);
#[repr(C)]
struct Line {
    size: u32,
    key: *mut c_void,
    number: u32,
    file: *const i8,
    addr: u64,
}
#[repr(C)]
struct Symbol {
    size: u32,
    type_index: u32,
    reserved: [u64; 2],
    index: u32,
    len: u32,
    base: u64,
    flags: u32,
    value: u64,
    address: u64,
    register: u32,
    scope: u32,
    tag: u32,
    name_len: u32,
    max_name: u32,
    name: [u8; 512],
}

pub fn profile(work: impl FnOnce()) {
    let done = AtomicBool::new(false);
    let id = unsafe { GetCurrentThreadId() };
    let mut hits: Vec<u64> = Vec::new();
    std::thread::scope(|sc| {
        let h = sc.spawn(|| unsafe {
            timeBeginPeriod(1);
            let t = OpenThread(0x0002 | 0x0008, 0, id); // suspend, read registers
            let mut out = Vec::new();
            while !done.load(SeqCst) {
                std::thread::sleep(std::time::Duration::from_micros(900));
                let mut c = Box::new(Context([0; 1232]));
                c.0[0x30..0x34].copy_from_slice(&0x0010_0001u32.to_le_bytes()); // control registers
                if SuspendThread(t) == u32::MAX {
                    continue;
                }
                let ok = GetThreadContext(t, &mut *c);
                ResumeThread(t);
                if ok != 0 {
                    out.push(u64::from_le_bytes(c.0[0xF8..0x100].try_into().unwrap()));
                }
            }
            out
        });
        work();
        done.store(true, SeqCst);
        hits = h.join().unwrap();
    });
    unsafe {
        let p = GetCurrentProcess();
        SymSetOptions(0x10 | 0x2); // load line numbers, undecorate
        let exe = std::env::current_exe().unwrap();
        let dir = std::ffi::CString::new(exe.parent().unwrap().to_str().unwrap()).unwrap();
        let img = std::ffi::CString::new(exe.to_str().unwrap()).unwrap();
        let a = SymInitialize(p, dir.as_ptr(), 0);
        let b = SymLoadModuleEx(p, 0, img.as_ptr(), std::ptr::null(), GetModuleHandleW(std::ptr::null()), 0, std::ptr::null(), 0);
        if a == 0 || b == 0 {
            println!("symbols unavailable: {a} {b:x} error {}", GetLastError());
        }
        let (mut lines, mut funs): (HashMap<String, usize>, HashMap<String, usize>) = Default::default();
        for a in &hits {
            let mut l: Line = std::mem::zeroed();
            l.size = std::mem::size_of::<Line>() as u32;
            let mut d = 0;
            let name = if SymGetLineFromAddr64(p, *a, &mut d, &mut l) != 0 {
                let f = std::ffi::CStr::from_ptr(l.file).to_string_lossy();
                format!("{}:{}", f.rsplit(['\\', '/']).next().unwrap_or("?"), l.number)
            } else {
                "?".into()
            };
            *lines.entry(name).or_default() += 1;
            let mut s: Symbol = std::mem::zeroed();
            s.size = 88;
            s.max_name = 511;
            let mut d = 0;
            let f = if SymFromAddr(p, *a, &mut d, &mut s) != 0 {
                String::from_utf8_lossy(&s.name[..s.name_len.min(511) as usize]).to_string()
            } else {
                "?".into()
            };
            *funs.entry(f).or_default() += 1;
        }
        for (title, m, n) in [("function", funs, 16), ("line", lines, 60)] {
            let mut v: Vec<_> = m.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            println!("--- by {title}, {} samples", hits.len());
            for (k, c) in v.into_iter().take(n) {
                println!("{:5.1}%  {k}", 100.0 * c as f64 / hits.len() as f64);
            }
        }
    }
}
