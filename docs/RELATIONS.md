# Relations between the men

A network of format 3 (FORMATS.md) may have relations: rows of weights, not for "a knight on f3" but for "the knight on f3 is protected by a pawn", or, more exactly, for "the pawn on g2 looks at the
knight on f3". A relation that holds adds its row to the sums of both views, like a man does. All neurons of the first layer may see them, or only the last ones.

**Whose ideas these are.** Public: that neurons see who attacks and protects whom ("threat inputs": Stockfish since version 18, January 2026, and PlentyChess 8). *True pairs* are the same kind of input: a man on his square and the man he looks at on that
one's square. Stockfish 19 (September 2026) has inputs for pairs of pawns too. Its threat inputs leave out pairs that never come alone, as far as the AI that wrote this remembers; here they were found by counting, and are added up when the network is
loaded. Thought of here (some of it may exist elsewhere): contacts, relations for a part of the neurons only, how a position's relations are found and kept. The code is BOJE's own; it was written without that of another engine.

## The inputs
"Looks at" means: attacks (a man of the other side) or protects (one of its own). Long-range men look along free squares at the first man of either colour; pins do not matter. Kings look at others too.
Looks at a king are no true pairs, but they are contacts, those of a pawn as well. Every relation is seen by both sides: squares are turned by `flip` as for the men (FORMATS.md), colours are "own" (0) and "foe" (1).

| family | bit | rows | which row |
|---|---|---|---|
| true pairs | 1 | 77,280 | (looker's colour x 2 + colour of the man he looks at) x 5 + that man's kind, times 3,864, plus the number of (kind of looker, from, to) |
| contacts | 2 | 9,216 | ((man's colour x 6 + kind) x 64 + square) x 12 + looker's colour x 6 + looker's kind: at least one man of that kind looks at the man there |
| pawn pairs | 1 << 31 | 2,304 | two pawns on the same file or on neighbouring ones; the first is the one on the lower file, or on the lower rank of the same file: (its colour x 48 + its square - 8) x 24 + (12 if the second one stands on the next file) + the second one's colour x 6 + its rank - 1 (ranks 0 to 7) |

Kinds are 0 to 5: pawn, knight, bishop, rook, queen, king. The 3,864 numbers of (kind, from, to) count, in this order, all looks of a pawn that moves up, a knight, a bishop, a rook, a queen, a king and a pawn
that moves down (kind 6; a foe's pawn) from every square of an empty board, squares and targets in ascending order. A network has true pairs or contacts, never both.
In a middle game about 36 pairs hold, and 12 rows for each side go or come from one evaluated position to the next.

## The file
Behind an ordinary network of format 3, all numbers little endian:

| bytes | what |
|---|---|
| 8 | `BOJEREL1` |
| 4 | width of the first layer (the same as in the head) |
| 4 | number of families, 1 to 4 |
| 8 for each family | its bit, its number of rows |
| rows x width | the weights as bytes, -63 to 63, family after family, neurons in the order of the file; neurons that see no relations have zeros |
| | |
| 8 | or `BOJEREL2`, the short form: behind the list of families stands how many of the last neurons have weights in the file (4 bytes), and the rows are only that long. Half the size if half of the neurons see relations |
| | |
| 8 | optional: `BOJEFST1`, then last layers in the form of the network's own ones: those of the cheap look |

The loader refuses everything else, with the reason: other families, weights beyond 63, bytes at the end that it does not know (until December 2026 it ignored them, and a network with relations played
without them and without a word).

**The program takes its size from the network that is built in** (build.rs): so many of the last neurons see relations, `rel::RELW`, a power of two or all. Its rows are only that long. In a program for a network
without relations the search and the evaluation are the same machine code as before there were any, and it refuses networks that have some; one with short rows refuses a network in which more neurons see
relations; one with long rows takes every network, but does more work than it has to, and says so in its answer to `uci`. `BOJE_RELW=<n>` overrules the network, for tests and measurements.

## How the engine works them out (kept.rs)
The relations' part of the sums is kept apart from that of the men and joins it in the second layer. Every ply of the search remembers for which position its part is; the most similar of eight plies (five before,
two behind, or the last position at this ply itself) is the start, and only the rows that go and come between the two positions are added. If a king has crossed the middle, each side starts from the last position
that it has seen this way round.

**What goes and comes, true pairs.** Along each of the eight lines a man is looked at by one man at most, and from each knight's jump too. So a position is sixteen sets of squares: along which direction the man on a
square is looked at. A pair stays from one position to another if both men stay and the squares between them are free in both: one fill finds all of them at once. What is left over goes or comes.
**Folded pairs.** Some pairs always hold together: a pawn that protects a pawn is in their pawn pair; rooks and queens on a line, bishops and queens on a diagonal, two knights, pawns of two sides look at each other;
a bishop or queen that a pawn looks at looks back. Such pairs are looked for once, and their rows are added up when the network is loaded (folded.rs). No row gets more than two parts, so 63 + 63 fits into a byte.
The rows of pairs lie in memory in an order in which both views' numbers come from each other by an exclusive or.
**Contacts.** The attack sets of the twelve kinds of men are known from the facts (facts.rs); a contact stays if the man on the square and the kind of looker stay.

**Rows** lie 128 higher in memory than they are worth. A row that comes and one that goes are interleaved byte by byte, and one instruction multiplies them with +1 and -1 and adds the neighbours: the 128 cancels, and
as a difference of two bytes lies between -255 and 255, nothing is cut off before it reaches the 16-bit sums. (Those may go round in between: only the end counts. 32 men, 256 pairs or contacts and 120 pawn pairs reach at
most 32 x 127 + 256 x 63 + 120 x 63 = 27,752 beyond the bias. Should a network ever go beyond 32,767, all programs would go round in the same way.)

| processor | finding | adding |
|---|---|---|
| AVX-512 with VBMI2, VPOPCNTDQ, GFNI ... (kept.rs has the list; AMD since Zen 4, Intel's Ice Lake and servers) | wide.rs: pictures in two registers, squares with a change moved together by one instruction, all row numbers at once (pairs.rs; contacts by square in face.rs) | 512 sums at a time in 16 registers; contacts two rows in one step |
| AVX2 | look.rs: four directions at a time; the ten or so looks that are left one by one, both views in one 64-bit number | 128 sums at a time in eight registers |
| any other, browser | look.rs, one direction after the other | 64 sums at a time, written so that compilers can use what there is |

All of them give the same sums, so the same moves. `BOJE_ANEW=1` is the slow control: `Rel::each` finds all relations man by man, and their rows are added one by one. For it the program keeps the rows in the order of the
file, 40 to 80 megabytes with true pairs, which it otherwise drops after loading.

## The cheap look
A network may have a second set of last layers behind the relations, which judge without them (`BOJEFST1`). Then the search first takes a cheap look: the men and the facts alone. It is enough if its value lies further than a
margin outside the window (`look_qs` in the capture search, `look_low` at depth 1 to 3, `look_deep` below; `full_if_needed` in search.rs). The hash table marks cheap values (tt.rs: they are stored 17,600 further from zero), a full
look replaces them later, and the learned corrections learn from full looks only. Without such layers every look is full.

## Rules that were learned the hard way
* The men's sums belong to a place in the tree, not to a position: ask the slot's `ok`.
* What belongs together is forgotten together (`clear_cache`, at every new game and every change of the network): sums, and the pictures of the positions that they are of.
* The facts known are those of the position looked at last, which may be a child: ask whose they are.
* Whoever finds the facts has to write down the twelve attack sets too (`facts::Sets`), in every variant for a processor.
* A program without relations must not pay for them. What only such a network needs stands under `if RELW > 0` or in a list of length 0 (`NnState::looks`), and `evaluate` calls the looks through pointers: rustc (1.97) stops
  inlining small functions into every function from which it can follow the calls too far, and the search became 1% slower without a word.
* Neurons that see relations may change places only among themselves (`nnue::places`), and the rows have to follow them.

## Tests
They need a program with relations: a network that has some, or `BOJE_RELW=1024`.

* `cargo test --release`: tests/nnue3.rs compares made-up networks with a plain evaluation that reads the file by itself and finds the relations square by square, from this page. tests/look.rs goes through random games, crowded
  boards and many networks in turn, against sums built anew, and tries files that must be refused. Next to the routines: the numbers of the rows, adding on any bytes, the two finders against each other.
* `cargo test --release --features same --test tree`: relations without weight, the tree of the network without relations, node by node.
* `cargo test --release --features check --test tree`: every look of a search against a state that has kept nothing.
