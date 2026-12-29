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
#[cfg(not(target_arch = "wasm32"))]
pub mod commands;
#[cfg(not(target_arch = "wasm32"))]
pub mod datagen;
#[cfg(not(target_arch = "wasm32"))]
pub mod duel;
pub mod facts;
pub mod hce;
pub mod history;
#[cfg(not(target_arch = "wasm32"))]
pub mod import;
#[cfg(not(target_arch = "wasm32"))]
pub mod lab;
#[cfg(not(target_arch = "wasm32"))]
pub mod micro;
pub mod neighbour;
pub mod nnue;
pub mod params;
pub mod picker;
#[cfg(all(feature = "prof", windows))]
pub mod prof;
pub mod position;
pub mod search;
pub mod style;
pub mod threats;
pub mod tt;
pub mod types;
#[cfg(not(target_arch = "wasm32"))]
pub mod uci;
pub mod util;
pub mod web;

/// Build the lookup tables and load the embedded network.
pub fn init() {
    attacks::init();
    position::init();
    nnue::init();
}
