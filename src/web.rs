//! BOJE in a web page. JavaScript writes a command into a shared buffer, calls
//! `boje_call`, and reads the JSON answer from the same buffer. One thread; run
//! it inside a Web Worker so that the page stays responsive.
//!
//! ```text
//! state <fen> | <moves>                       legal moves and game status
//! go <fen> | <moves> | ms nodes lines [name=value ...]
//! new                                         forget everything learned
//! hands                                       use the hand-written evaluation
//! line <fen> | <moves> | <moves ahead>        the same line in chess notation
//! ```

use crate::position::*;
use crate::search::*;
use crate::tt::TT;
use crate::types::*;
use crate::util::Clock;
use std::cell::UnsafeCell;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

struct Web {
    buf: Vec<u8>,
    s: Option<Box<Searcher>>,
    /// The networks loaded so far, each with a number made from its bytes. They stay in memory until the page is closed (nnue.rs), and the
    /// page hands its network over at every new game: with relations each time would cost 64 megabytes more.
    nets: Vec<(u64, &'static crate::nnue::Net)>,
}
struct Cell(UnsafeCell<Web>);
// WebAssembly without threads: nothing can run at the same time.
unsafe impl Sync for Cell {}
static WEB: Cell = Cell(UnsafeCell::new(Web { buf: Vec::new(), s: None, nets: Vec::new() }));

#[allow(clippy::mut_from_ref)]
fn web() -> &'static mut Web {
    unsafe { &mut *WEB.0.get() }
}

/// Make room for `len` bytes and return the address of the buffer.
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn boje_buffer(len: usize) -> *mut u8 {
    let w = web();
    if w.buf.len() < len {
        w.buf.resize(len, 0);
    }
    w.buf.as_mut_ptr()
}

/// Runs the command in the first `len` bytes; returns the length of the answer.
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn boje_call(len: usize) -> usize {
    let w = web();
    let cmd = String::from_utf8_lossy(&w.buf[..len]).to_string();
    let out = answer(&cmd);
    boje_buffer(out.len());
    web().buf[..out.len()].copy_from_slice(out.as_bytes());
    out.len()
}

/// Use the network file in the first `len` bytes of the buffer. Returns 1 if it
/// fits this build.
#[cfg_attr(target_arch = "wasm32", no_mangle)]
pub extern "C" fn boje_network(len: usize) -> usize {
    let s = searcher();
    let Web { buf, nets, .. } = web();
    let b = &buf[..len];
    let step = |h: u64, x: &[u8]| (h ^ u64::from_le_bytes(x.try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    let (words, rest) = (b.chunks_exact(8), b.chunks_exact(8).remainder());
    let number = rest.iter().fold(words.fold(len as u64, step), |h, &x| step(h, &[x, 0, 0, 0, 0, 0, 0, 0]));
    let known = nets.iter().find(|x| x.0 == number).map(|x| x.1);
    match known.map_or_else(|| crate::nnue::load_bytes(b), Ok) {
        Ok(n) => {
            if known.is_none() {
                nets.push((number, n));
            }
            s.set_net(n);
            s.force_hce = false;
            s.sh.tt.clear();
            s.new_game();
            1
        }
        Err(_) => 0,
    }
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "page")]
extern "C" {
    fn boje_progress(ptr: *const u8, len: usize);
}

/// Tell the page what BOJE thinks after every finished depth.
pub fn progress(l: &Line, p: &Position, nodes: u64) {
    let s = line_json(l, p, 6);
    let s = format!("{{\"depth\":{},\"nodes\":{nodes},\"line\":{s}}}", l.depth);
    #[cfg(target_arch = "wasm32")]
    unsafe {
        boje_progress(s.as_ptr(), s.len())
    };
    #[cfg(not(target_arch = "wasm32"))]
    let _ = s;
}

fn line_json(l: &Line, p: &Position, max: usize) -> String {
    let mut q = *p;
    let (mut san_pv, mut uci_pv) = (Vec::new(), Vec::new());
    for &m in l.pv.iter().take(max) {
        if !q.is_legal(m) {
            break;
        }
        san_pv.push(format!("\"{}\"", san(&q, m)));
        uci_pv.push(format!("\"{}\"", m.uci()));
        q.make(m);
    }
    let mate = if l.score.abs() >= MATE_BOUND {
        let n = (MATE - l.score.abs() + 1) / 2;
        if l.score > 0 { n } else { -n }
    } else {
        0
    };
    format!(
        "{{\"uci\":\"{}\",\"san\":\"{}\",\"score\":{},\"mate\":{mate},\"pv\":[{}],\"path\":[{}]}}",
        l.mv.uci(),
        san(p, l.mv),
        l.score,
        san_pv.join(","),
        uci_pv.join(",")
    )
}

fn searcher() -> &'static mut Searcher {
    web().s.get_or_insert_with(|| {
        crate::init();
        let sh = Arc::new(Shared::with_tt(TT::new(32), 1));
        let mut s = Box::new(Searcher::new(0, sh));
        s.quiet_output = true;
        s
    })
}

fn error(e: &str) -> String {
    format!("{{\"error\":\"{}\"}}", e.replace(['"', '\\'], "'"))
}

fn setup(fen: &str, moves: &str) -> Result<(Position, Vec<Position>), String> {
    let fen = fen.trim();
    let mut p = if fen.is_empty() || fen == "startpos" { Position::start() } else { Position::from_fen(fen)? };
    let mut line = vec![p];
    for m in moves.split_whitespace() {
        let mv = p.parse_move(m).ok_or_else(|| format!("illegal move {m}"))?;
        p.make(mv);
        line.push(p);
    }
    Ok((p, line))
}

/// Standard algebraic notation.
pub fn san(p: &Position, m: Move) -> String {
    let mut c = *p;
    c.make(m);
    let tail = if !c.in_check() {
        ""
    } else if c.has_legal_move() {
        "+"
    } else {
        "#"
    };
    if m.is_castle() {
        return format!("{}{tail}", if m.flag() == flag::CASTLE_K { "O-O" } else { "O-O-O" });
    }
    let (f, t) = (m.from(), m.to());
    let pt = (p.board[f] & 7) as usize;
    let mut s = String::new();
    if pt == PAWN {
        if m.is_capture() {
            s.push((b'a' + (f & 7) as u8) as char);
        }
    } else {
        s.push(['P', 'N', 'B', 'R', 'Q', 'K'][pt]);
        let l = p.legal_moves();
        let rivals: Vec<usize> = l
            .as_slice()
            .iter()
            .filter(|x| x.to() == t && x.from() != f && (p.board[x.from()] & 7) as usize == pt)
            .map(|x| x.from())
            .collect();
        if !rivals.is_empty() {
            let name = sq_name(f);
            if rivals.iter().all(|r| r & 7 != f & 7) {
                s.push_str(&name[..1]);
            } else if rivals.iter().all(|r| r >> 3 != f >> 3) {
                s.push_str(&name[1..]);
            } else {
                s.push_str(&name);
            }
        }
    }
    if m.is_capture() {
        s.push('x');
    }
    s += &sq_name(t);
    if m.is_promo() {
        s.push('=');
        s.push(['N', 'B', 'R', 'Q'][m.promo_type() - KNIGHT]);
    }
    s + tail
}

fn state(p: &Position, line: &[Position]) -> String {
    let l = p.legal_moves();
    let reps = line.iter().filter(|q| q.key == p.key).count();
    let over = if l.n == 0 {
        if p.in_check() { "checkmate" } else { "stalemate" }
    } else if p.insufficient() {
        "insufficient material"
    } else if p.rule50 >= 100 {
        "fifty-move rule"
    } else if reps >= 3 {
        "threefold repetition"
    } else {
        ""
    };
    let moves: Vec<String> =
        l.as_slice().iter().map(|&m| format!("{{\"uci\":\"{}\",\"san\":\"{}\"}}", m.uci(), san(p, m))).collect();
    format!(
        "{{\"fen\":\"{}\",\"turn\":\"{}\",\"check\":{},\"over\":\"{over}\",\"moves\":[{}]}}",
        p.fen(),
        if p.stm == 0 { "w" } else { "b" },
        p.in_check(),
        moves.join(",")
    )
}

/// The same commands, one a line on standard input (`BOJE rules`), for programs that want to ask
/// about the rules of chess.
#[cfg(not(target_arch = "wasm32"))]
pub fn serve() {
    for l in std::io::stdin().lines() {
        let Ok(l) = l else { return };
        println!("{}", answer(&l));
    }
}

pub fn answer(cmd: &str) -> String {
    let s = searcher();
    let (word, rest) = cmd.trim().split_once(' ').unwrap_or((cmd.trim(), ""));
    let f: Vec<&str> = rest.split('|').collect();
    let field = |i: usize| f.get(i).copied().unwrap_or("");
    match word {
        "new" => {
            s.sh.tt.clear();
            s.new_game();
            "{}".into()
        }
        "hands" => {
            s.force_hce = true;
            s.sh.tt.clear();
            s.new_game();
            "{}".into()
        }
        // Other engines answer in coordinates; people prefer "Nf3".
        "line" => match setup(field(0), field(1)) {
            Ok((mut p, _)) => {
                let mut out = Vec::new();
                for m in field(2).split_whitespace() {
                    let Some(mv) = p.parse_move(m) else { break };
                    out.push(format!("\"{}\"", san(&p, mv)));
                    p.make(mv);
                }
                format!("{{\"pv\":[{}]}}", out.join(","))
            }
            Err(e) => error(&e),
        },
        "state" => match setup(field(0), field(1)) {
            Ok((p, line)) => state(&p, &line),
            Err(e) => error(&e),
        },
        "go" => {
            let (p, line) = match setup(field(0), field(1)) {
                Ok(x) => x,
                Err(e) => return error(&e),
            };
            let mut nums = [1000u64, u64::MAX, 1];
            let mut clock: Option<Vec<u64>> = None;
            s.p = Default::default();
            for (i, x) in field(2).split_whitespace().enumerate() {
                if let Some(c) = x.strip_prefix("clock=") {
                    // white, black, white's increment, black's increment, in ms
                    clock = Some(c.split(',').map(|y| y.parse().unwrap_or(0)).collect());
                } else if let Some((k, v)) = x.split_once('=') {
                    s.p.set(k, v.parse().unwrap_or(0));
                } else if i < 3 {
                    nums[i] = x.parse().unwrap_or(nums[i]);
                }
            }
            s.params_changed();
            s.multipv = nums[2].clamp(1, 40) as usize;
            s.sh.stop.store(false, Relaxed);
            s.sh.tt.new_search();
            let timed = clock.filter(|c| c.len() == 4);
            // The way to the page and back. Without a clock nobody counts it.
            s.overhead = if timed.is_some() { 10 } else { 0 };
            let lim = Limits {
                movetime: if timed.is_some() { None } else { Some(nums[0].max(1)) },
                time: timed.as_ref().map_or([None; 2], |c| [Some(c[0]), Some(c[1])]),
                inc: timed.as_ref().map_or([0; 2], |c| [c[2], c[3]]),
                nodes: if nums[1] == 0 { u64::MAX } else { nums[1] },
                ..Limits::default()
            };
            let keys: Vec<u64> = line.iter().map(|q| q.key).collect();
            let t = Clock::now();
            s.go(&p, &keys, &lim, t);
            let lines: Vec<String> = s
                .lines
                .iter()
                .filter(|l| l.mv.is_some())
                .map(|l| line_json(l, &p, 12))
                .collect();
            format!(
                "{{\"depth\":{},\"nodes\":{},\"ms\":{},\"lines\":[{}]}}",
                s.lines.first().map_or(0, |l| l.depth),
                s.nodes,
                t.ms() as u64,
                lines.join(",")
            )
        }
        _ => error("unknown command"),
    }
}
