//! Picks the network that gets embedded: BOJE_NET if set, else nets/BOJE-20.bjnn.
//! The sizes compiled into the engine are read from the head of that file, unless
//! the environment sets them (BOJE_L1, BOJE_KB, BOJE_L2, BOJE_KEEP, BOJE_SW, BOJE_FACTS, BOJE_RELW).
//! BOJE_STUB=1 takes only the sizes and embeds nothing: for the browser, where the page
//! hands over the network anyway, and for the program for every PC (folder everybody), where
//! one part has the network for all.
fn main() {
    println!("cargo:rerun-if-env-changed=BOJE_NET");
    let d = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let f = std::env::var("BOJE_NET").unwrap_or(format!("{d}/nets/BOJE-20.bjnn"));
    println!("cargo:rerun-if-changed={f}");
    println!("cargo:rerun-if-env-changed=BOJE_STUB");
    if std::env::var("BOJE_STUB").is_ok() {
        let none = format!("{}/none", std::env::var("OUT_DIR").unwrap());
        std::fs::write(&none, b"").unwrap();
        println!("cargo:rustc-env=BOJE_NET_FILE={none}");
    } else {
        println!("cargo:rustc-env=BOJE_NET_FILE={f}");
    }
    let b = std::fs::read(&f).unwrap_or_default();
    let deep = b.starts_with(b"BOJENET3");
    let word = |at: usize| b.get(at..at + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    let sizes = [
        ("BOJE_L1", word(8)),
        ("BOJE_KB", word(12)),
        ("BOJE_L2", word(100).filter(|_| deep)),
        ("BOJE_L3", word(104).filter(|_| deep)),
        ("BOJE_SETS", word(16).filter(|_| deep)),
        ("BOJE_KEEP", b.get(115).map(|&x| x as u32).filter(|_| deep)),
        // Without a width, the states of a man concern all neurons.
        ("BOJE_SW", word(116).filter(|_| deep && b[113] > 0).map(|w| if w > 0 { w } else { word(8).unwrap() })),
        ("BOJE_FACTS", word(120).filter(|_| deep && b[113] == 16)),
        ("BOJE_RELW", relations(&b)),
    ];
    for (name, size) in sizes {
        println!("cargo:rerun-if-env-changed={name}");
        if let (Some(n), Err(_)) = (size, std::env::var(name)) {
            println!("cargo:rustc-env={name}={n}");
        }
    }
}

/// So many of the last neurons see the relations between the men whose rows lie behind the ordinary part of the file (src/rel.rs), rounded up
/// to a power of two: the program keeps the rows only that long. With longer ones it would play the same moves, but slowly, and nobody
/// would notice. Rows without any weight are for measuring the time: all neurons. None: a program without relations.
fn relations(b: &[u8]) -> Option<u32> {
    let at = b.windows(8).position(|x| x == b"BOJEREL1" || x == b"BOJEREL2")?;
    let word = |i: usize| b.get(at + i..at + i + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()) as usize);
    let (l1, families) = (word(8)?, word(12)?);
    let rows = (0..families).map(|i| word(20 + 8 * i).unwrap_or(0)).sum();
    // The short form has weights for its last neurons only.
    let (head, width) = if b[at + 7] == b'2' { (20 + 8 * families, word(16 + 8 * families)?.clamp(1, l1)) } else { (16 + 8 * families, l1) };
    // The first neuron with a weight.
    let mut low = width;
    for r in b.get(at + head..)?.chunks_exact(width).take(rows) {
        low = r[..low].iter().position(|&x| x != 0).unwrap_or(low);
    }
    let cells = if low < width { (width - low).max(64).next_power_of_two().min(l1) } else { l1 };
    Some(cells as u32)
}
