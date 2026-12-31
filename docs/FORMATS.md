# BOJE's file formats

Two kinds of files: positions to learn from (`.bjd`) and networks (`.bjnn`). `tests/nnue.rs` and
`tests/nnue3.rs` contain slow and simple versions of the arithmetic below, written from this page.

## Conventions

- Squares: a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63. Bit i of a set is square i.
- Colours: white 0, black 1. Kinds of men: 0 pawn, 1 knight, 2 bishop, 3 rook, 4 queen, 5 king.
- Scores are whole numbers from the side to move's point of view. The expected result behind a
  score is 1 / (1 + e^(-score / 400)), so 100 points are a little less than a pawn.
- All numbers are little-endian.

## Positions: 32 bytes each, one after the other

| at | size | what |
| ---: | ---: | --- |
| 0 | 8 | the occupied squares, as a set |
| 8 | 16 | 32 half bytes, the lower half first: colour * 8 + kind of the men on these squares, in the order of the squares |
| 24 | 2 | score (i16) |
| 26 | 2 | a second score, for example an evaluation without search, or the number in the source file |
| 28 | 1 | result of the game for the side to move: 0 loss, 1 draw, 2 win |
| 29 | 1 | flags. 1: black is to move; 2: the best move is a capture or promotion; 4: check; 8: from a search tree, not from a game; 16 and 32: the true score is at least / at most this one |
| 30 | 1 | half-moves since the last capture or pawn move |
| 31 | 1 | depth of the search behind the score |

## Networks: what goes in

Everything is computed twice, as White and as Black see the board. For the view of colour P:

1. If P is Black, the ranks are turned: square ^= 56. If P's king then stands on files e to h, the
   files are mirrored: square ^= 7.
2. Every man switches on one input: `bucket * 768 + (384 if it is the enemy's) + kind * 64 + square`.
   The bucket is looked up by the square of P's king in a table of the file.

One of eight sets of last layers is chosen by the number of men: `min(7, (men - 2) / 4)`.

The last neurons may also see relations between the men, for example that one protects another:
[RELATIONS.md](RELATIONS.md).

## Format 3 (`BOJENET3`), used by the network that comes with BOJE

**Sums.** Each view has L1 sums (i16): the bias plus the rows of all inputs that are on.

**Facts.** The last SW sums of each view also get a row for each of the facts below.

**Squares.** The values of the side to move come first, then the other side's:

    v = clamp(sum, 0, 255)        a = (v * v + 128) >> 8        0 .. 254

**Second layer**, 16 neurons:

    y[i] = (f32)(sum over j of w2[i][j] * a[j]) * s2[i] + b2[i]

With K > 0 in the head of the file, w2[i][j] is zero unless (j / 4 - i) mod 16 < K. So a neuron is
connected to K of the 16 groups of four in every block of 64 inputs, those that K rotations of a
512-bit register bring to its place.

**Output.** 32-bit floating point numbers, added in exactly this order and without fused
multiply-add, so that every computer gets the same evaluation:

    t[i]  = min(max(y[i], 0), 1) * w4[i] + min(y[i] * y[i], 1) * w4[16 + i]
    t[i] += t[i + 8] for i < 8;    t[i] += t[i + 4] for i < 4;
    t[i] += t[i + 2] for i < 2;    t[0] += t[1]
    evaluation = (i32)((t[0] + b4) * 400)

**Third layer** (L3 = 32; the network that comes with BOJE has one). It reads the 32 numbers
x = (min(max(y, 0), 1), min(y * y, 1)) of the second layer. The file has 32-bit floating point numbers;
the program works with whole numbers, whose sums are exact in any order:

    X[j] = x[j] * 4096, the nearest whole number (the even one of two)
    step = the largest |w3[r][j]| of neuron r / 16383       (64-bit; if it is 0, all W are 0)
    W[j] = w3[r][j] / step, the nearest whole number (halves away from zero)
    z[r] = min(max(b3[r] + (f32)(sum over j of X[j] * W[j]) * (f32)(step / 4096), 0), 1)

Then t[i] begins with z[i] * w4[i] + z[i + 16] * w4[i + 16], and the two terms of y above are added one
after the other, with w4[32 + i] and w4[48 + i].

### The file

| at | size | what |
| ---: | ---: | --- |
| 0 | 8 | `BOJENET3` |
| 8, 12, 16 | 4 each | L1 (a multiple of 64), number of king buckets, number of sets of last layers (8) |
| 20 | 4 | flags, 1: files are mirrored (always) |
| 24, 28, 32 | 4 each | 255, 254, 400 |
| 36 | 64 | king bucket for each square of the king, after step 1 |
| 100, 104 | 4 each | 16 (neurons of the second layer), neurons of the third layer (0 or 32) |
| 108 | 8 | 0, 1, 2, 1, 1, kind of rows (0 none, 4 attacked men, 16 facts), 0, K |
| 116, 120 | 4 each | SW, and with kind 16 the sum of the numbers of the groups of facts |
| 128 | | rows of the inputs: i8 [buckets * 768][L1] |
| | | bias: i16 [L1] |
| | | rows of the facts: i8 [rows][SW], the attacked men first, then the groups in the order of the table below |
| | | for each of the 8 sets: w2 i8 [16][2 * L1], s2 f32 [16], b2 f32 [16], w3 f32 [L3][32], b3 f32 [L3], w4 f32 [L3 + 32], b4 f32 |
| | | then perhaps the relations, see [RELATIONS.md](RELATIONS.md) |

The network that comes with BOJE has L1 = 1024, 8 king buckets, K = 4, SW = 64, the groups
16 + 32 + 2048 + 4096 + 8192 + 16384, L3 = 32, and true pairs and pawn pairs for its last 512 neurons.

### The facts

That a network may be told about attacks is a publicly known idea; the choice of these groups is
our own. "Attacks" means the board as it is: sliders stop at the first man of either colour, and pins
do not matter. An "attack set" is what all men of one kind and colour attack together. `side` is 0
for the view's own men and 1 for the enemy's; `man` = (side * 6 + kind) * 64 + square.

| number | group | rows | a row for ... |
| ---: | --- | ---: | --- |
| - | attacked men | 6144 | each man but the kings that the enemy attacks |
| 8 | form | 6912 | each pawn, by the pawns near it |
| 16 | pawns | 384 | a pawn that is passed, isolated or doubled |
| 32 | shelter | 120 | each king and kind of enemy men: how many squares around the king they attack |
| 2048 | reach | 320 | each side and kind but pawns: how many free squares they attack |
| 4096 | checks | 24 | each side and kind: from how many squares they could safely give check |
| 8192 | pins | 1536 | a man alone between a king and an enemy slider |
| 16384 | push | 768 | a piece that an enemy pawn would attack after a step |
| 32768 | passer | 640 | a passed pawn, by what is ahead of it |
| 33554432 | finer | 40960 | an attacked man, in 64 states instead of 8 |

**attacked men**: `state * 768 + man`, state = 2 * class + (1 if a man of its own side defends it).
The class is that of the cheapest attacker: 0 pawn, 1 knight or bishop, 2 rook, 3 queen or king.

**form**: `form * 96 + side * 48 + square - 8`, form = support + 6 * trouble + 18 * (an enemy pawn is
ahead on its file) + 36 * (an own pawn is ahead on its file). "Beside" means the files next to it.

    support  0 own pawns beside it, but all further ahead     1 no own pawn beside it at all
             2 the best is one further back                   3 one is level with it
             4 one guards it, none is level                   5 one guards it, one is level
    trouble  0 no enemy pawn ahead beside it                  1 one, but not in reach
             2 one in reach (it could be taken)

**pawns**: `side * 64 + square` if no enemy pawn is ahead on its file or beside it (passed);
`128 + side * 64 + square` if no own pawn is beside it (isolated); `256 + side * 64 + square` if an own
pawn is ahead on its file (doubled).

**shelter**, always: `(side * 6 + kind) * 10 + n`. side is that of the king, kind that of the enemy
men, n = 0 .. 9 the number of squares in their attack set among the king's own and its neighbours.

**reach**, if there is such a man: `(side * 5 + kind - 1) * 32 + min(n, 31)`. n squares of the attack
set hold no own man and are not attacked by an enemy pawn.

**checks**, knight to queen, if n > 0: `(side * 4 + kind - 1) * 3 + min(n, 3) - 1`. n squares of the
attack set hold no own man, are attacked by no enemy, and from there such a man attacks the enemy king.

**pins**, for each of the eight lines from a king, if exactly one man stands between it and an enemy
rook, bishop or queen that moves along that line: `man` if it belongs to the king's side (it is
pinned), `768 + man` if not (moving it gives check).

**push**, for every knight, bishop, rook or queen that no enemy pawn attacks now, but that one would
attack after one step, or two from where it starts: `man`. The squares it passes and reaches must be
empty, and the last one not attacked by an own pawn.

**passer**, for every passed pawn: `state * 128 + side * 64 + square`. state: 0 an enemy man on the
square ahead, 1 an own man there, 2 it is empty but the enemy attacks it, 3 empty and safe but not all
further ones, 4 everything up to the last rank is empty and safe.

**finer**, together with the row of the attacked man, `((side * 5 + kind) * 64 + square) * 64 + state`,
state = 16 * attacker + 4 * defender + 2 * (two or more kinds attack it) + (two or more kinds defend
it). attacker as the class above; defender: 0 none, 1 pawn, 2 knight or bishop, 3 rook, queen or king.

A program built for some groups also plays networks that lack some of them; the other way round it
refuses the file.

## Format 2 (`BOJENET2`), the first networks

The sums (i16 weights, 1020 = 1.0) are followed by one output for each of the eight sets:

    v = clamp(sum >> 2, 0, 255)      q = (v * v) >> 1      S = sum over both views of q * w
    evaluation = (S + bias) / 83232                        83232 = 65025 * 512 / 400

The head is that of format 3 up to byte 100 (with 1020, 1024, 400 at 24), then zeros up to 128. It is
followed by the rows of the inputs i16 [buckets * 768][L1], the bias i16 [L1], the output weights
i16 [8][2 * L1] (side to move first) and their bias i32 [8]. The bias of the sums contains 2 more than
trained, which rounds the shift.
