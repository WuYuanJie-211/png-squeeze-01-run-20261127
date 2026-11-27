[![png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/WuYuanJie-211/png-squeeze-01-run-20261127/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/WuYuanJie-211/png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

# png-squeeze-01-run-20261127

A lossless PNG compressor for the make.fun `png-squeeze-01` bounty: 8 screenshots
of 1280×720 RGBA, recompressed pixel-exact (including the RGB of fully
transparent pixels) into the smallest valid PNG the program can build in
60 seconds on one CPU.

## How it works

- **Form choice.** Each image is tried as palette (type 3, frequency and
  luminance orderings), grey (type 0), grey+alpha (type 4), RGB (type 2) and
  RGBA (type 6); a tRNS key is used only when every transparent pixel shares
  one colour, no opaque pixel uses it, and alpha is only 0/255.
- **Filter choice.** All five PNG filters are computed per row; the per-row
  winner is picked by a zlib level-4 pass over the row with the previous
  32 KiB of chosen rows as dictionary (the reference's brute-force search),
  screened against fixed filter 0 by zlib level 6.
- **DEFLATE.** A Zopfli-style optimal parser: cached 3-byte hash-chain
  matches (with explicit same-row and same-column shortcuts), a forward
  shortest-path DP over a sparse length set, Huffman lengths rebuilt each
  round from a lazy greedy start, and adaptive token-stream block splitting
  when a split pays for its header. The stream is inflated back and compared
  byte-for-byte before it is accepted; on any failure it falls back to
  zlib level 9.
- **Determinism.** All budgets are fixed by raw size; the program never
  reads the wall clock, so two runs are byte-identical.

## Results (local, kit scorer)

| set | score |
| --- | --- |
| practice | 745,112 |
| validation k=1 | 749,362 |
| validation k=2 | 752,112 |
| validation k=3 | 755,902 |

Single-core practice run: ~51 s for all 8 images (limit 60 s).

Practice set, per instance (scored bytes = IDAT stream; PNG chunk overhead
is not counted by the checker):

| instance | bytes | points |
| --- | --- | --- |
| i001 | 11,356 | 774 |
| i002 | 49,809 | 730 |
| i003 | 98,081 | 727 |
| i004 | 99,574 | 733 |
| i005 | 15,510 | 779 |
| i006 | 166,598 | 734 |
| i007 | 59,097 | 720 |
| i008 | 22,961 | 762 |

## Run it

```sh
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=<output-dir> node main.ts
```

Node 22, built-ins only, no network. Output: `<output-dir>/<id>/image.png`.
