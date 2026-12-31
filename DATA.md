# What BOJE's network learned from

**BOJE's network was trained with data of the Leela Chess Zero project and with the collection
[sf-searchtree-bt4](https://huggingface.co/datasets/xushawn/sf-searchtree-bt4) by xushawn. Both are made
available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) (ODbL).**

BOJE did not teach itself, and this page says whose knowledge is in it. It is about the network of
version 20, `nets/BOJE-20.bjnn`
(SHA-256 `a33856457533c2206de974fbb3e92ab68afc3fe522113e84958384f4a3d5b1bf`).

| part | positions | who judged them |
| --- | --- | --- |
| nearly everything: 103.5 billion samples, most positions more than once | from training games of Leela Chess Zero of the years 2022 to 2024 | Leela's own search, in those games |
| in this, once: 15% of 1.5 billion samples | calm but odd ones: a few moves away from those games, and from BOJE's own search trees | Stockfish 19 at a first glance (a search of depth 1), asked through its normal UCI interface |
| last lesson A, 3 billion samples | 84% from Leela's games | Leela's own search |
| | 14% calm positions out of Stockfish's search trees (sf-searchtree-bt4) | one look of BT4, a network of the Leela project |
| | 2% calm but odd ones of our own, as above | one look of t3-512x15x16h, a network of the Leela project |
| last lesson B, 1.5 billion samples | 87% from Leela's games | Leela's own search |
| | 13% calm but odd ones of our own | one look of t3-512x15x16h |

(Counted in the same way, version 18 had read 55 billion. Its page spoke only of the last 26.)

A look is what a network says about a position without any search. BOJE plays with the mean of the two
networks that came out of the last lessons; then the 520 numbers of its very last step were fitted once more,
on 70% positions of Leela's games and 30% of sf-searchtree-bt4. The numbers of its search (`src/params.rs`)
were tuned by games of BOJE against itself.

The program that trained the network is our own too; it is not part of this copy.

No weights and no files of another engine are in BOJE. The rules of its search are largely those of Stockfish
and its school, and the first values of its numbers lay near theirs; games of BOJE against itself have since
moved most of them, some fixed ones are still the same (more in the [README](README.md)). The first eleven
versions learned only from BOJE's own games; they were much weaker.

## Where the data comes from

- **Leela's games.** The Leela project publishes the training games of its volunteers:
  [why it does so](https://lczero.org/blog/2021/06/the-importance-of-open-data/). Many thanks to everybody who
  gave computer time for them. We read them in the packed form ("binpack") that linrock publishes for
  training chess networks: `huggingface.co/datasets/linrock/test80-2022`, `-2023` and `-2024`.
- **sf-searchtree-bt4**, files 000 and 001: positions that Stockfish's search has asked its evaluation about,
  chosen by lot, calm ones only, each with one look of BT4. Many thanks to xushawn, who made and published it.

## What we changed

The licence wants changes to the data to be open as well.

**The games.** The program that changed them is part of BOJE: `BOJE import`, in `src/import.rs`. It turns the
packed games into single positions (`docs/FORMATS.md`), for example the first of 16 parts of a month:

    zstd -dc <month>.binpack.zst | BOJE import - part0.bjd 1000000000 4 16 0 <seed>

It leaves out

- positions in check, and those where the next move is a capture or a promotion;
- the first 16 half-moves of every game, because they repeat too often;
- positions with more than 80 half-moves since the last capture or pawn move;
- positions that the makers of the file have marked as unusable;
- three of four positions that were decided long ago (a score of 10,000 or more).

The rest is divided at random into as many parts as wanted; one block of games in 256 is in none of
them, for tests. Leela's converter had written her expected results as chess scores; the reader turns
them back into expected results p (`chance`) and writes x = 400 * ln(p / (1 - p)), with p kept between
0.001 and 0.999. For the last 18 billion samples and the last lessons the network of version 19 had looked at the
positions first: what it judged well already came back rarely.

**sf-searchtree-bt4.** The same reader; the filters for games mean nothing there, and neither do move, ply and
result. The first 100 blocks of each file were kept for the last step and for tests. Of the positions with 2 to
8 men 40% were taken, with 9 to 13 men 70%, by lot, of the others all. Their scores were brought to the scale of the
scores in the games: x as above, then a * x + b, rounded and kept between -2763 and 2763 (right to one point):

| men | 2 to 5 | 6 to 9 | 10 to 13 | 14 to 17 | 18 to 21 | 22 to 25 | 26 to 29 | 30 to 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 0.9445 | 1.015 | 1.0063 | 0.9755 | 0.9522 | 0.9346 | 0.9248 | 0.92 |
| b | 1 | 8 | 11 | 14 | 17 | 19 | 17 | 12 |

"Calm" means that nobody is in check and no capture or promotion wins material at once (`calm` in
`src/datagen.rs`).
