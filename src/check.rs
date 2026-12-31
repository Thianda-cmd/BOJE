//! For tests/tree.rs only, in programs with one of the features "same" and "check": the evaluations of a whole search are compared
//! with those of a state that has kept nothing.
//!
//! With "same", a network whose relations have no weight, and whose cheap look has the same last layers, plays exactly the tree of
//! the network without relations. The corrections then learn from cheap looks too.

use crate::hce::KNOWN;
use crate::nnue::NnState;
use crate::position::Position;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

/// Evaluations taken from the hash table that were examined; those that were not the position's own (the table compares 16 bits of
/// the key); those of them that are equal to its cheap value, but are not marked as cheap.
pub static FROM_TABLE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Every value that may enter the hash table (key, value, cheap), and every one that came out of it and was not the position's own
/// (with the position): so a test can find the look that it comes from.
pub static LOOKS: Mutex<Vec<(u64, i16, bool)>> = Mutex::new(Vec::new());
pub static STRANGE: Mutex<Vec<(u64, i16, bool, String)>> = Mutex::new(Vec::new());

fn limit(v: i32) -> i32 {
    v.clamp(-KNOWN + 1, KNOWN - 1)
}

/// Every look must be the same as one that starts from nothing.
pub fn look(nn: &NnState, p: &Position, cheap: bool, v: i32) {
    assert_eq!(v, nn.look_anew(p, cheap), "{} look at {}", if cheap { "cheap" } else { "full" }, p.fen());
}

pub fn note(p: &Position, cheap: bool, v: i32) {
    LOOKS.lock().unwrap().push((p.key, v as i16, cheap));
}

/// Does the value that the hash table has for this position belong to it? (Against a lone king it is not the network's word.)
pub fn from_table(nn: &NnState, p: &Position, cheap: bool, v: i32) {
    if !nn.active() || p.colors.iter().any(|men| men.count_ones() == 1) {
        return;
    }
    FROM_TABLE[0].fetch_add(1, Relaxed);
    if v != limit(nn.look_anew(p, cheap)) {
        FROM_TABLE[1].fetch_add(1, Relaxed);
        FROM_TABLE[2].fetch_add((!cheap && nn.two_looks() && v == limit(nn.look_anew(p, true))) as u64, Relaxed);
        STRANGE.lock().unwrap().push((p.key, v as i16, cheap, p.fen()));
    }
}

/// The table's cheap value may be that of another position with the same 16 bits of the key. An engine without relations believes
/// it, so the comparison with one has to believe it too, although the full look says something else. But that look must be right.
pub fn believe(nn: &NnState, p: &Position, known: i32, v: i32) -> i32 {
    if v != known {
        assert_eq!(v, limit(nn.look_anew(p, false)), "full look at {}", p.fen());
        FROM_TABLE[1].fetch_add(1, Relaxed);
    }
    known
}
