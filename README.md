# BOJE

BOJE is a chess engine. It speaks UCI, so every chess program that runs UCI engines can play and
analyse with it. It is written in Rust with nothing but the standard library, and its neural network
is inside the program: one file, nothing to set up. This is version 18.

**How strong is it?** No rating list has tested BOJE yet. Our own measurement, December 2026: 320 games
on one computer, 5 seconds a side plus 0.05 seconds a move, against ten engines: Stockfish 19,
PlentyChess 8, Reckless 0.9, Coda 0.9.4, Viridithas 20, Obsidian 16, Stormphrax 8, Berserk 14,
Clover 9.1 and Halogen 16. On the scale of their ratings in the CCRL blitz list BOJE came out at
**3776, give or take 21**. The 21 points are only the luck of the games. The clock was much shorter than
in the lists, and BOJE was built for that very computer, which has AVX-512. On processors without it
BOJE thinks much slower (see below), so expect less there.

**Who made it?** The code was written by an AI, Claude by Anthropic. Mikolaj Boje started the
project and gives it its direction. No code, table or network of another engine is in BOJE; the ideas that
everybody uses, from alpha-beta search to efficiently updatable networks, were written anew.

**What did it learn from?** BOJE's network was trained with data of the Leela Chess Zero project, which
is made available under the Open Database License (ODbL). For a small part of the training Stockfish 19
and a network of the Leela project were asked for their judgement of more positions.
[DATA.md](DATA.md) says exactly what BOJE owes to whom, and how the data was changed.

## What is different in BOJE

These ideas are our own. Some may exist elsewhere as well; if you know where, please tell us.

- **Facts for the last neurons.** A network usually sees which man stands where and has to work out the
  rest. 64 neurons on each side of BOJE's are told what a player sees at a glance: which men are
  attacked, by what, and whether they are defended; free squares and safe checks for every kind of man;
  attacked squares around the kings; pins; pawn steps that would hit a piece; passed, isolated and
  doubled pawns. (That networks may know about attacks is a known idea; the choice, and finding all of
  it in one pass, are ours: `src/facts.rs`.)
- **A second layer that turns.** Each of its 16 neurons is connected to a quarter of the inputs, chosen
  so that the processor only has to rotate a few registers at the end (`src/nnue.rs`).
- **A search compiled for its own numbers.** The search exists once more for each known set of its
  settings, with the numbers built in: the same moves, about 6% faster (`src/params.rs`).
- **A look at the neighbour.** Two threads often share one processor core. While BOJE waits for memory it
  works ahead, but only if the other half of its core is idle (`src/neighbour.rs`; so far only with
  AVX-512 on Windows).
- **A style for one side.** `Style = Aggressive` bends the evaluation only in favour of the side that
  BOJE plays, so that it attacks without fearing for its own king (`src/style.rs`).

## Building it

With Rust 1.89 or newer (<https://rustup.rs>) this makes `target/release/BOJE` for your own computer:

    cargo build --release

`sh build_all.sh` (on Windows in Git Bash) makes programs for others, in the folder `dist`:

| build | for processors with | positions a second |
| --- | --- | ---: |
| `avx512` | AVX-512 with VNNI, VBMI2 and GFNI: AMD since Zen 4, Intel Ice Lake to Rocket Lake, new Xeons | 1,050,000 |
| `avx512f` | the first AVX-512: Intel Skylake-X, Cascade Lake | 530,000 |
| `avx2` | AVX2 and BMI2: Intel since Haswell (2013), AMD since Zen (2017) | 430,000 |
| `x86-64` | every 64-bit PC | 225,000 |

(`BOJE bench 15` on one computer, one thread.) All builds search alike: `BOJE bench 13` has to say 346961
nodes. If BOJE ends at once without a word, the build is not for your processor; Intel's Core
processors since the 12th generation, for example, have no AVX-512. `cargo test --profile quick` runs
the tests. So far BOJE has only been built and tested on Windows; if anything goes wrong on Linux or macOS,
please tell us.

## Using it

UCI options: `Hash` in MB (16), `Threads` (1), `MultiPV` (1), `Ponder` (false), `Clear Hash`, `Move Overhead`, the
milliseconds a move needs to reach the board and come back (20), `EvalFile`, another network file, and
`Style`, Normal or Aggressive (Normal).

BOJE has no opening book, learns nothing between games, writes no files and does not go online. It does
not know endgame tablebases and Chess960 yet.

## Reporting a fault

Please open an issue with the position (FEN) and the moves before it, what was sent to BOJE and what it
answered (most chess programs can write a log), the build, your processor and system, and what
`BOJE bench 13` says.

## Licence

BOJE is free software under the [GNU General Public License, version 3](LICENSE) or later, with the short
additional terms in [NOTICE](NOTICE). In plain words:

- You may run it, test it, analyse and play matches with it, and share it.
- You may learn from it: from its games, its evaluations and its ideas, also to train engines and
  networks of your own.
- You may change it. If you pass on a changed version, or a program that contains parts of BOJE, its
  complete source code has to be open under the same licence.
- Credit stays: say that it is based on BOJE by Mikolaj Boje. A changed version needs a name of its own.

The plain words are a help; the licence and the notice count.
