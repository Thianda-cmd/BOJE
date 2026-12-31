# BOJE

BOJE is a chess engine. It speaks UCI, so every chess program that runs UCI engines can play and
analyse with it. It is written in Rust with nothing but the standard library, and its neural network
is inside the program: one file, nothing to set up. This is version 20.

An AI has written it, and its search owes most of what it knows to Stockfish: see
[Who made it?](#who-made-it) and [Thanks](#thanks).

## Trying it

**Windows 10 or newer:** take `BOJE-20.zip` from the [releases](../../releases), unpack it and add `BOJE-20.exe` to
your chess program as a new UCI engine. The one file is for all 64-bit processors by Intel and AMD.
**Linux and macOS:** so far you have to [build it](#building-it) yourself.

- Started alone, BOJE shows an empty window: it waits for the commands of a chess program.
- BOJE is not signed, so Windows may stop a downloaded copy with the words "Windows protected your PC". "More
  info" brings the button "Run anyway". (With Smart App Control, Windows 11 may refuse it altogether.)
- Is it the right file? The release page shows the SHA-256 sum of the zip file, and
  `certutil -hashfile BOJE-20.zip SHA256` works out that of your copy.
- For long games give it more `Hash` than the 16 MB it starts with, and as many `Threads` as it may use.

## How strong is it?

No rating list has tested BOJE yet. What there is so far are games on one computer, the author's laptop: one
thread each, 5 seconds a side plus 0.05 seconds a move, 64 MB of hash, well-known openings, December 2026.

| version 20 against | games | won | drawn | lost | in Elo points |
| --- | ---: | ---: | ---: | ---: | --- |
| Stockfish 19 | 384 | 24 | 287 | 73 | 45 behind, give or take 17 |
| Triumviratus 9.0 | 383 | 22 | 300 | 61 | 35 behind, give or take 16 |
| Gaia 4.5.2 | 383 | 23 | 321 | 39 | 15 behind, give or take 14 |
| BOJE 19 | 380 | 46 | 302 | 32 | 13 ahead, give or take 16 |

So all three are ahead of BOJE, Stockfish and Triumviratus clearly. Version 19 has played more than 1,000 games against each of them
under the same conditions (58, 66 and 54 points behind, each give or take 9) and about 340 against each of nine others: it was
level with Coda 0.9.4 and Reckless 0.9 and ahead of PlentyChess 8, Obsidian 16, Viridithas 20, Berserk 14,
Clover 9.1, Stormphrax 8 and Halogen 16.

Before you quote a number:

- On the scale of the CCRL blitz list version 19 came out at 3802, give or take 20, in 320 games against ten
  engines. Stockfish 19 stands at 3793 there. **That does not make BOJE the stronger one:** in direct games it is
  clearly behind, as the table says.
- The margins are only the luck of the games. The clock was much shorter than in rating lists, and the laptop had
  other work to do at the same time.
- The BOJE that played was built for that very computer, which has AVX-512. The one for everybody is about 5%
  slower there, and slower again on processors without AVX-512 ([table](#building-it)): expect a little less.
- With equally many positions a move the network of version 20 beats that of version 19 by 22 points (17 to 27) at
  10,000 positions and by 16.5 (12 to 21) at 40,000. Besides, the program is about 5% faster.

## Who made it?

The code was written by an AI, Claude by Anthropic. Mikolaj Boje started the project and gives it its direction.

**The search** follows the one of Stockfish and of engines of its school, in places step by step. No code was
copied in: Claude wrote it from what it remembers of those programs. In some places that memory is close to the original:
whoever knows Stockfish will recognise the order of the steps, the rules of the hash table, several small tests with their
conditions and some of the first numbers (games of BOJE against itself have tuned most of them since). A comparison of
version 18 with Stockfish 17.1 and 19 found no copied passages. Exchanges are counted out the way Ethereal does it.

**The network** and the program that trains it are our own; no file or network of another engine is in BOJE.
The ideas it stands on are public: efficiently updatable networks were invented by Yu Nasu, and that a network may see
who attacks and protects whom is known from Stockfish ("threat inputs") and PlentyChess.

**What did it learn from?** Nearly everything from games of Leela Chess Zero that her project publishes; a little
from positions out of Stockfish's search, collected by xushawn and judged by a network of the Leela project; and in one early
lesson from positions that Stockfish 19 had judged. BOJE's network was trained with data of the Leela Chess Zero project and with the
collection sf-searchtree-bt4, both made available under the Open Database License (ODbL).
[DATA.md](DATA.md) says exactly what BOJE owes to whom, and how the data was changed.

## What is different in BOJE

These things are our own work. Some of them may exist elsewhere as well; if you know where, please tell us.

- **Facts for the last neurons.** A network usually sees which man stands where and has to work out the
  rest. 64 neurons on each side of BOJE's are told what a player sees at a glance: which men are
  attacked, by what, and whether they are defended; free squares and safe checks; attacked squares around the
  kings; pins; pawn steps that would hit a piece; passed, isolated and doubled pawns (`src/facts.rs`).
- **Relations for half of the neurons.** 512 of the 1,024 neurons on each side see which man attacks or protects
  which. The kind of input is Stockfish's. Ours is that only a part of the neurons pays for it, and how the pairs
  that come and go are found (`src/rel.rs`, `src/kept.rs`, [docs/RELATIONS.md](docs/RELATIONS.md)).
- **A second layer that turns.** Each of its 16 neurons is connected to a quarter of the inputs, chosen
  so that the processor only has to rotate a few registers at the end (`src/nnue.rs`).
- **A search compiled for its own numbers.** Most engines have the numbers of their search built in. BOJE
  can read them from memory, which tuning needs, and has the search once more for each known set of them,
  with the numbers built in: the same moves, about 6% faster (`src/params.rs`).
- **A look at the neighbour.** Two threads often share one processor core. While BOJE waits for memory it
  works ahead, but only if the other half of its core is idle (`src/neighbour.rs`; so far only with
  AVX-512 on Windows).
- **A style for one side.** `Style = Aggressive` bends the evaluation only in favour of the side that BOJE plays, so
  that it attacks without fearing for its own king. (To prefer one's own side is an old idea: contempt, or optimism in
  Stockfish. The terms are ours: `src/style.rs`.)

## Reading the source

`src/lib.rs` begins with a map of all files. The search is in `search.rs`, `picker.rs`, `history.rs` and `tt.rs`, the
network in `nnue.rs`, `facts.rs`, `rel.rs` and `kept.rs`. [docs/FORMATS.md](docs/FORMATS.md) and
[docs/RELATIONS.md](docs/RELATIONS.md) say exactly what the network computes; the tests compare the fast code with
slow and simple versions written from these pages. In `src/params.rs` many numbers are zero: ideas that are
switched off because they have not proved themselves yet, each with a word about where it comes from.

`cargo test --profile quick` runs the tests.

## Building it

You need Rust 1.89 or newer (<https://rustup.rs>), and what Rust needs for linking: on Windows Microsoft's C++
Build Tools (its installer offers them), on Linux a C compiler such as gcc. This makes `target/release/BOJE`
for your own computer:

    cargo build --release

And this makes one program for every 64-bit PC, `dist/BOJE-20.exe` (on Linux and macOS without `.exe`), in a
few minutes:

    cargo everybody

BOJE is in it four times, compiled for different processors. When it starts, it takes the best part that
the processor can run:

| part | for processors with | positions a second |
| --- | --- | ---: |
| `avx512` | AVX-512 with VNNI, VBMI2 and GFNI: AMD since Zen 4, Intel Ice Lake to Rocket Lake, new Xeons | 1,450,000 |
| `avx2` | AVX2 and BMI2: Intel Core since Haswell (2013), AMD since Zen (2017) | 1,260,000 |
| `sse4` | SSE4.2 and POPCNT: Intel since 2008, AMD since 2011 | 510,000 |
| `plain` | nothing special: every 64-bit PC | 330,000 |

The speeds are from `BOJE bench 15`, one thread, on the one computer we could test (AMD, Zen 4), which was in use at
the time; other processors may differ. All parts search alike: `BOJE bench 13` has to say 395161
nodes, and `cargo everybody` makes sure of it in every part that your computer can run. The environment
variable `BOJE_PART`, for example `BOJE_PART=avx2`, takes a part on purpose.

Give others only this program: the one of `cargo build --release` may end at once, without a word, on
another computer. On Windows it needs Windows 10 or later, like all programs made with Rust; a program built on
Linux may not start where the C library (glibc) is older than on your computer. For processors of another kind,
such as Apple's, `cargo everybody` builds the `plain` part alone.

If your own program is slow: the answer to `uci` has a line `info string code for ... processors`. If it
says `plain` on a modern PC, `RUSTFLAGS` or `cargo install --git` has kept our settings (`.cargo/config.toml`) out.

**Not tried yet:** Linux, macOS, any processor by Intel, any without AVX-512. (The other parts were tested on the same
AMD.) If anything goes wrong there, please tell us.

## Using it

UCI options: `Hash` in MB (16), `Threads` (1), `MultiPV` (1), `Ponder` (false), `Clear Hash`, `Move Overhead`, the
milliseconds a move needs to reach the board and come back (20), `EvalFile`, another network file, and
`Style`, Normal or Aggressive (Normal).

BOJE has no opening book, learns nothing between games, writes no files while it plays and does not go online.
It does not know endgame tablebases and Chess960 yet.

On Windows, copies of BOJE that run at the same time share one table of 62 MB in memory (`src/shared.rs`). It has no effect on
the moves and saves memory; many copies at once may be a little faster for it. Whoever measures strength in matches should
set the environment variable `BOJE_SHARE=no`.

## Reporting a fault

Please open an issue with the position (FEN) and the moves before it, what was sent to BOJE and what it
answered (most chess programs can write a log), your processor and system, the line `info string code for`
that BOJE answers to `uci`, and what `BOJE bench 13` says.

## Thanks

- **Stockfish** and everybody who writes and tests it: most of what BOJE's search knows was found and proven
  there, and that a network should see who attacks whom. Its search also chose, and its evaluation judged, a small part of
  the training positions.
- **Ethereal** (Andrew Grant), **Reckless**, **Viridithas** and **Berserk**, whose ways we recognise in our
  code; **Caissa** (corrections of the evaluation), **Koivisto** (Finn Eggers: sums kept for every king area),
  **PlentyChess** (threat inputs) and Marcel van Kervinck (how to find repetitions).
- **Leela Chess Zero** and the volunteers whose computers played the games BOJE has learned from, linrock,
  who packed them, and **xushawn**, who collected and published the positions of sf-searchtree-bt4.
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
- Credit stays, in the words that [NOTICE](NOTICE) gives. A changed version needs a name of its own.

The plain words are a help; the licence and the notice count.
