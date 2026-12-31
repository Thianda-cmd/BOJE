//! BOJE, a chess engine.
//!
//! * The board: `types`, `attacks`, `position` (moves, exchanges, FEN), `threats`.
//! * The evaluation: `nnue` (the network), `facts` (what its last neurons are told about
//!   attacks, checks, pins and pawns), `hce` (rules written by hand, from before the first network).
//! * The search: `search`, `picker` (move ordering), `history` (move statistics), `tt` (hash
//!   table), `params` (all its numbers), `neighbour` (is the processor core shared?), `style`.
//! * Talking to others: `commands` (what the program can do), `uci`, and `web` for a web page.
//! * Tools: `bench`, `micro` and `prof` measure speed, `lab` and `duel` play matches between two
//!   settings and tune numbers, `datagen` and `import` make training data.

pub mod attacks;
#[cfg(not(target_arch = "wasm32"))]
pub mod bench;
#[cfg(any(feature = "same", feature = "check"))]
pub mod check;
#[cfg(not(target_arch = "wasm32"))]
pub mod commands;
#[cfg(not(target_arch = "wasm32"))]
pub mod datagen;
#[cfg(not(target_arch = "wasm32"))]
pub mod duel;
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni", target_feature = "avx512vbmi2", target_feature = "avx512vpopcntdq", target_feature = "avx512vl", target_feature = "gfni", target_feature = "bmi2"))]
pub mod face;
pub mod facts;
pub mod folded;
pub mod hce;
pub mod history;
pub mod keys;
#[cfg(not(target_arch = "wasm32"))]
pub mod import;
pub mod kept;
#[cfg(not(target_arch = "wasm32"))]
pub mod lab;
pub mod look;
#[cfg(not(target_arch = "wasm32"))]
pub mod micro;
pub mod neighbour;
pub mod nnue;
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni", target_feature = "avx512vbmi2", target_feature = "avx512vpopcntdq", target_feature = "avx512vl", target_feature = "gfni", target_feature = "bmi2"))]
pub mod pairs;
pub mod params;
pub mod picker;
#[cfg(all(feature = "prof", windows))]
pub mod prof;
pub mod position;
pub mod rel;
pub mod search;
pub mod shared;
pub mod style;
pub mod threats;
pub mod tt;
pub mod types;
#[cfg(not(target_arch = "wasm32"))]
pub mod uci;
pub mod util;
pub mod web;
#[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vnni", target_feature = "avx512vbmi2", target_feature = "avx512vpopcntdq", target_feature = "avx512vl", target_feature = "gfni", target_feature = "bmi2"))]
pub mod wide;

/// Build the lookup tables and load the embedded network.
pub fn init() {
    attacks::init();
    position::init();
    nnue::init();
}
