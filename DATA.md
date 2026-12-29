# What BOJE's network learned from

**BOJE's network was trained with data of the Leela Chess Zero project, which is made available under
the Open Database License (ODbL).**

BOJE did not teach itself, and this page says whose knowledge is in it. It is about the network of
version 18, `nets/N2bc.bjnn`
(SHA-256 `e802cda205c7ab5ddc3ae04e735937a0934ef46b17c9cf851651405d3258a96b`).

| part | positions | who judged them |
| --- | --- | --- |
| nearly everything: more than 26 billion samples, many positions more than once | from training games of Leela Chess Zero of the years 2022 to 2024 | Leela's own search, in those games |
| 15% of the samples in one of the two short last stages | calm but odd ones: a few moves away from those games, and from BOJE's own search trees | Stockfish 19 at a first glance (a search of depth 1), asked through its normal UCI interface |
| 14% of the samples in the other last stage | of the same kind | t3-512x15x16h, a network of the Leela project: its evaluation of the position, without search |

BOJE plays with the mean of the two networks that came out of the last stages. The numbers of its
search (`src/params.rs`) were tuned by games of BOJE against itself.

The program that trained the network is our own too; it is not part of this copy.

No weights and no files of another engine are in BOJE. The rules of its search are largely those of Stockfish
and its school, and the first values of its numbers lay near theirs; games of BOJE against itself have since
moved most of them, some fixed ones are still the same (more in the [README](README.md)). The first eleven
versions learned only from BOJE's own games; they were much weaker.

## Where the games come from

The Leela project publishes the training games of its volunteers under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/):
[why it does so](https://lczero.org/blog/2021/06/the-importance-of-open-data/). Many thanks to
everybody who gave computer time for them. We read them in the packed form ("binpack") that linrock
publishes for training chess networks: `huggingface.co/datasets/linrock/test80-2022`, `-2023` and
`-2024`.

## What we changed

The licence wants changes to the data to be open as well. The program that made them is part of
BOJE: `BOJE import`, in `src/import.rs`. It turns the packed games into single positions
(`docs/FORMATS.md`), for example the first of 16 parts of a month:

    zstd -dc <month>.binpack.zst | BOJE import - part0.bjd 1000000000 4 16 0 <seed>

It leaves out

- positions in check, and those where the next move is a capture or a promotion;
- the first 16 half-moves of every game, because they repeat too often;
- positions with more than 80 half-moves since the last capture or pawn move;
- positions that the makers of the file have marked as unusable;
- three of four positions that were decided long ago (a score of 10,000 or more).

The rest is divided at random into as many parts as wanted; one block of games in 256 is in none of
them, for tests. Leela's converter had written her expected results as chess scores; the reader turns
them back into expected results p (`chance`) and writes 400 * ln(p / (1 - p)).

"Calm" means that nobody is in check and no capture or promotion wins material at once (`calm` in
`src/datagen.rs`).
