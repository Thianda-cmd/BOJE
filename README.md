# BOJE

BOJE is a chess engine. It speaks UCI, so every chess program that runs UCI engines can play and
analyse with it. It is written in Rust with nothing but the standard library, and its neural network
is inside the program: one file, nothing to set up. This is version 18.

## Trying it

**Windows 10 or newer:** take `BOJE-18.zip` from the [releases](../../releases), unpack it and add `BOJE-18.exe` to
your chess program as a new UCI engine. The one file is for all 64-bit processors by Intel and AMD.
**Linux and macOS:** so far you have to [build it](#building-it) yourself.

- Started alone, BOJE shows an empty window: it waits for the commands of a chess program.
- BOJE is not signed, so Windows may stop a downloaded copy with the words "Windows protected your PC". "More
  info" brings the button "Run anyway". (With Smart App Control, Windows 11 may refuse it altogether.)
- Is it the right file? The release page shows the SHA-256 sum of the zip file, and
  `certutil -hashfile BOJE-18.zip SHA256` works out that of your copy.
- For long games give it more `Hash` than the 16 MB it starts with, and as many `Threads` as it may use.

## How strong is it?

No rating list has tested BOJE yet. Our own measurement, December 2026: 320 games on one computer, one
thread, 5 seconds a side plus 0.05 seconds a move, against ten engines: Stockfish 19, PlentyChess 8,
Reckless 0.9, Coda 0.9.4, Viridithas 20, Obsidian 16, Stormphrax 8, Berserk 14, Clover 9.1 and Halogen 16.
BOJE won 55, drew 230 and lost 35. On the scale of their ratings in the CCRL blitz list that is **3776, give
or take 21**. The 21 points are only the luck of the games. The clock was much shorter than in the lists,
and BOJE was built for that very computer, which has AVX-512. With AVX2 alone BOJE searches a tenth fewer
positions a second, on older processors only a third or a fifth as many (see below): expect less there.

**Who made it?** The code was written by an AI, Claude by Anthropic. Mikolaj Boje started the
project and gives it its direction. No file or network of another engine is in BOJE; the network, the program
that trains it and what the network sees are our own design. The search is another matter: it follows the one
of Stockfish and of engines of its school, in places step by step. Claude wrote it anew, but with what it knows
of those programs: whoever knows Stockfish will recognise the order of the steps, the rules of the hash table
and some of the first numbers (games of BOJE against itself have tuned them since). A comparison with
Stockfish 17.1 and 19 found no copied passages. Exchanges are counted out the way Ethereal does it, and
efficiently updatable networks were invented by Yu Nasu. We owe these people a lot: see [Thanks](#thanks).

**What did it learn from?** BOJE's network was trained with data of the Leela Chess Zero project, which
is made available under the Open Database License (ODbL). For a small part of the training Stockfish 19
and a network of the Leela project were asked for their judgement of more positions.
[DATA.md](DATA.md) says exactly what BOJE owes to whom, and how the data was changed.

## What is different in BOJE

These things are our own work. Some of them may exist elsewhere as well; if you know where, please tell us.

- **Facts for the last neurons.** A network usually sees which man stands where and has to work out the
  rest. 64 neurons on each side of BOJE's are told what a player sees at a glance: which men are
  attacked, by what, and whether they are defended; free squares and safe checks for every kind of man;
  attacked squares around the kings; pins; pawn steps that would hit a piece; passed, isolated and
  doubled pawns. (That networks may know about attacks is a known idea, Stockfish and PlentyChess use it
  too; the choice, and finding all of it in one pass, are ours: `src/facts.rs`.)
- **A second layer that turns.** Each of its 16 neurons is connected to a quarter of the inputs, chosen
  so that the processor only has to rotate a few registers at the end (`src/nnue.rs`).
- **A search compiled for its own numbers.** Most engines have the numbers of their search built in. BOJE
  can read them from memory, which tuning needs, and has the search once more for each known set of them,
  with the numbers built in: the same moves, about 6% faster (`src/params.rs`).
- **A look at the neighbour.** Two threads often share one processor core. While BOJE waits for memory it
  works ahead, but only if the other half of its core is idle (`src/neighbour.rs`; so far only with
  AVX-512 on Windows).
- **A style for one side.** That an engine prefers its own side is an old idea (contempt; optimism in
  Stockfish). `Style = Aggressive` uses it for attacking: it bends the evaluation only in favour of the side
  that BOJE plays, so that it attacks without fearing for its own king. The terms are ours (`src/style.rs`).

## Building it

You need Rust 1.89 or newer (<https://rustup.rs>), and what Rust needs for linking: on Windows Microsoft's C++
Build Tools (its installer offers them), on Linux a C compiler such as gcc. This makes `target/release/BOJE`
for your own computer:

    cargo build --release

And this makes one program for every 64-bit PC, `dist/BOJE-18.exe` (on Linux and macOS without `.exe`), in a
minute or two:

    cargo everybody

BOJE is in it four times, compiled for different processors. When it starts, it takes the best part that
the processor can run:

| part | for processors with | positions a second |
| --- | --- | ---: |
| `avx512` | AVX-512 with VNNI, VBMI2 and GFNI: AMD since Zen 4, Intel Ice Lake to Rocket Lake, new Xeons | 2,160,000 |
| `avx2` | AVX2 and BMI2: Intel Core since Haswell (2013), AMD since Zen (2017) | 1,940,000 |
| `sse4` | SSE4.2 and POPCNT: Intel since 2008, AMD since 2011 | 770,000 |
| `plain` | nothing special: every 64-bit PC | 420,000 |

The speeds are from `BOJE bench 15`, one thread, on the one computer we could test (AMD, Zen 4) while it had
nothing else to do; other processors may differ. All parts search alike: `BOJE bench 13` has to say 346961
nodes, and `cargo everybody` makes sure of it in every part that your computer can run. The environment
variable `BOJE_PART`, for example `BOJE_PART=avx2`, takes a part on purpose.

Give others only this program: the one of `cargo build --release` may end at once, without a word, on
another computer. On Windows it needs Windows 10 or later, like all programs made with Rust; a program built on
Linux may not start where the C library (glibc) is older than on your computer. For processors of another kind,
such as Apple's, `cargo everybody` builds the `plain` part alone.

If your own program is slow: the answer to `uci` has a line `info string code for ... processors`. If it
says `plain` on a modern PC, `RUSTFLAGS` or `cargo install --git` has kept our settings (`.cargo/config.toml`) out.

`cargo test --profile quick` runs the tests. So far BOJE has only been built and tested on Windows 11; if
anything goes wrong elsewhere, please tell us.

## Using it

UCI options: `Hash` in MB (16), `Threads` (1), `MultiPV` (1), `Ponder` (false), `Clear Hash`, `Move Overhead`, the
milliseconds a move needs to reach the board and come back (20), `EvalFile`, another network file, and
`Style`, Normal or Aggressive (Normal).

BOJE has no opening book, learns nothing between games, writes no files while it plays and does not go online.
It does not know endgame tablebases and Chess960 yet.

## Reporting a fault

Please open an issue with the position (FEN) and the moves before it, what was sent to BOJE and what it
answered (most chess programs can write a log), your processor and system, the line `info string code for`
that BOJE answers to `uci`, and what `BOJE bench 13` says.

## Thanks

- **Stockfish** and everybody who writes and tests it: most of what BOJE's search knows was found and proven
  there. Stockfish 19 also judged a small part of the training positions.
- **Ethereal** (Andrew Grant), **Reckless**, **Viridithas** and **Berserk**, whose ways we recognise in our
  code; **Caissa** (corrections of the evaluation), **Koivisto** (Finn Eggers: sums kept for every king area)
  and Marcel van Kervinck (how to find repetitions).
- **Leela Chess Zero** and the volunteers whose computers played the games BOJE has learned from, and linrock,
  who packed them.
- The **Chess Programming Wiki**, where all of us look things up.

## Licence

BOJE is free software under the [GNU General Public License, version 3](LICENSE) or later, with the short
additional terms in [NOTICE](NOTICE). In plain words:

- You may run it, test it, analyse and play matches with it, and share it. If you pass on the program, let
  README, LICENSE, NOTICE and DATA.md go with it (they are in the zip file) and say where its source code is:
  the address of this page is enough.
- You may learn from it: from its games, its evaluations and its ideas, also to train engines and
  networks of your own.
- You may change it. If you pass on a changed version, or a program that contains parts of BOJE, its
  complete source code has to be open under the same licence.
- Credit stays: say that it is based on BOJE by Mikolaj Boje. A changed version needs a name of its own.

The plain words are a help; the licence and the notice count.
