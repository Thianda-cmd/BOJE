//! The start of the one program for every 64-bit PC. The engine is in it several times, each time
//! compiled for other processors. Here the best part is chosen that this processor can run.
//! `cargo everybody` (src/main.rs) puts it together.

struct Part {
    name: &'static str,
    fits: fn() -> bool,
    start: fn(),
}

/// A part and what it needs. The question whether the processor has that must be open until the program
/// runs: for all that this file itself is compiled for, the compiler answers yes, whatever the processor.
macro_rules! part {
    ($part:ident $($feature:tt)*) => {{
        #[cfg(any($(target_feature = $feature),*))]
        compile_error!("one.rs has to be compiled for every processor, or it finds that all parts fit");
        Part {
            name: $part::uci::BUILT_FOR,
            fits: || true $(&& is_x86_feature_detected!($feature))*,
            // The network is in the plain part, the others borrow it.
            start: || $part::commands::start(plain::nnue::EMBEDDED),
        }
    }};
}

/// All parts and what they need, the best one first: a list from src/main.rs, who asks the compiler.
static PARTS: &[Part] = &include!(env!("BOJE_PARTS"));

fn main() {
    let wish = std::env::var("BOJE_PART").unwrap_or_default();
    let mut wanted = PARTS.iter().filter(|p| wish.is_empty() || p.name == wish).peekable();
    if wanted.peek().is_none() {
        let names: Vec<_> = PARTS.iter().map(|p| p.name).collect();
        eprintln!("BOJE_PART={wish}: there is no such part, only {}.", names.join(", "));
        std::process::exit(1);
    }
    match wanted.find(|p| (p.fits)()) {
        Some(part) => (part.start)(),
        None => {
            eprintln!("BOJE_PART={wish}: this processor cannot run that part.");
            std::process::exit(2);
        }
    }
}
