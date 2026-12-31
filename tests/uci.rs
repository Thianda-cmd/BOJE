//! The program itself over its standard input: whatever comes while it thinks, it goes on listening.
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::time::Duration;

struct Engine {
    child: Child,
    to: ChildStdin,
    from: Receiver<String>,
    /// Answers seen so far, whatever was waited for.
    moves: usize,
}

impl Engine {
    fn new() -> Engine {
        let mut child = Command::new(env!("CARGO_BIN_EXE_BOJE")).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let (to, out) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
        let (tx, from) = channel();
        std::thread::spawn(move || BufReader::new(out).lines().map_while(Result::ok).try_for_each(|l| tx.send(l)));
        Engine { child, to, from, moves: 0 }
    }
    fn say(&mut self, b: &[u8]) {
        self.to.write_all(b).unwrap();
        self.to.flush().unwrap();
    }
    /// The next line that begins like this, or None if none comes for so long.
    fn wait(&mut self, start: &str, ms: u64) -> Option<String> {
        loop {
            let l = self.from.recv_timeout(Duration::from_millis(ms)).ok()?;
            self.moves += l.starts_with("bestmove") as usize;
            if l.starts_with(start) {
                return Some(l);
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

#[test]
fn nothing_makes_it_deaf() {
    for go in ["go infinite", "go ponder wtime 60000 btime 60000", "go", "go mate 9", "go depth 200"] {
        for order in ["position startpos moves e2e4", "setoption name MultiPV value 1", "ucinewgame", "go infinite", "uci"] {
            let mut e = Engine::new();
            e.say(format!("position startpos\n{go}\n").as_bytes());
            std::thread::sleep(Duration::from_millis(50));
            e.say(format!("{order}\nisready\n").as_bytes());
            assert!(e.wait("readyok", 20000).is_some(), "{order} during {go}: deaf");
            e.say(b"stop\nposition startpos moves e2e4\ngo depth 3\n");
            while e.moves < if order.starts_with("go") { 3 } else { 2 } {
                assert!(e.wait("bestmove", 20000).is_some(), "{order} during {go}: a move is missing");
            }
        }
    }
}

#[test]
fn what_means_nothing_disturbs_nothing() {
    let mut e = Engine::new();
    e.say(b"position startpos\ngo infinite\n");
    // The last one is a folder's name as Windows programs write it.
    e.say(b"debug on\nfoo bar\n\nM\xfcller\nisready\n");
    assert!(e.wait("readyok", 20000).is_some());
    let quiet = std::time::Instant::now();
    while quiet.elapsed().as_millis() < 200 {
        assert!(e.wait("bestmove", 200).is_none(), "the search is over, though nobody ended it");
    }
    e.say(b"stop\n");
    assert!(e.wait("bestmove", 20000).is_some());
}

/// In a line that chess programs pass over, before "uciok".
#[test]
fn it_says_for_which_processors_it_was_compiled() {
    let mut e = Engine::new();
    e.say(b"uci\n");
    let line = format!("info string code for {} processors", boje_core::uci::BUILT_FOR);
    assert_eq!(e.wait("info string code", 20000), Some(line));
    assert!(e.wait("uciok", 20000).is_some());
}

/// Once the opponent has played the expected move, the clock decides, whatever else is said.
#[test]
fn after_a_ponderhit_the_clock_decides() {
    let mut e = Engine::new();
    e.say(b"position startpos\ngo ponder wtime 20000 btime 20000\n");
    std::thread::sleep(Duration::from_millis(50));
    let t = std::time::Instant::now();
    e.say(b"ponderhit\nsetoption name MultiPV value 1\n");
    assert!(e.wait("bestmove", 15000).is_some());
    assert!(t.elapsed().as_millis() > 100, "a hasty move");
}

#[test]
fn a_list_of_searches_is_worked_off() {
    let mut e = Engine::new();
    e.say(b"position startpos\ngo nodes 20000\nposition startpos moves e2e4\ngo depth 6\nisready\n");
    let mut last = String::new();
    while let Some(l) = e.wait("", 20000) {
        if l.starts_with("bestmove") {
            break;
        }
        last = l;
    }
    assert!(last.contains("nodes 20000 "), "the first search was cut short: {last}");
    assert!(e.wait("bestmove", 20000).is_some());
}
