# Scoring large corpora

A query's score for a document is the dot product of their weight vectors, divided by the two
norms. The dot product is summed over the query's features: for each, every document of its
posting list gets `query weight × document weight` added to its score. The matcher has two ways
of doing this, and picks one by the size of the corpus. Both give the same matches, in the same
order, with the same scores to the last bit.

## Small corpora: the scan

Up to 32,768 documents, the matcher keeps a score per document of the corpus — at most 256 KiB,
which fits in the CPU cache. The query's features are taken one at a time, each list added into
the array. Then the array is gone over, and the documents that can get into the selection of the
best `top_k` are offered to it (see [The floor](#the-floor)).

## Large corpora: blocks

With a million documents, the score array is 8 MB, and adding a posting into it is a cache miss —
the time goes into waiting for memory. So for a large corpus the matcher goes over the corpus
**a block of 8,192 documents at a time**:

- For each block, every feature of the query adds its postings in that block into a block-local
  array of 64 KiB, which stays in the L1 or L2 cache. Each feature keeps its place in its
  list, so the lists are still read once, front to back.
- At the end of the block, its documents that can get into the selection are offered to it, and
  the array is cleared for the next block.

The size is a trade-off rather than the cache's. A larger block does less of what is done once
per block, but its array is further from the core; the array is gone over in order once per
block, though, and a posting adds into it at a scattered place. On an Apple M5 Pro and an AMD
EPYC 9554 (Zen 4) alike, blocks of 8,192 and 16,384 documents are the fastest, within the noise
of each other; at a million documents one of 4,096 is 1–6% slower, and one of 2,048 3–10%. On
Zen 4 that is with an array of twice its 32 KiB L1. `benches/block_sizes.sh` measures them on
a machine of one's own, and the build can use another size; see
[Performance](performance.md#the-block-size).

The features are added in the same order as in the scan, so every score is the same
floating-point sum.

### The floor

Because whole blocks are finished one after another, the selection knows its current `top_k`
while the later blocks are still to come. The worst of them is the **floor**: a document that
scores below it cannot get in. Once the selection is full, almost no document can; the matcher
checks this with a single multiplication (`score ≤ norm × floor × |q|`) and does not compute the
similarity at all. The scan does the same, as it goes over its array.

Nearly no document passes: of the half a million documents a query of a million names gives a
score, some 300 are offered. So the array is not gone over a document at a time, but a cell of 32
documents (see below) at a time: whether any of them passes is tested without a branch per
document, which the compiler turns into vector instructions, and only a cell where one does is
gone over again. This costs less than noting which documents a query gives a score to, as the
matcher did up to 0.4.2: that took a write for every posting, and reading the scores back in the
order they were noted.

## Skipping cells

On a **sorted** corpus, documents next to each other look alike — the `IVANOV`s are together, then
the `IVANOVA`s. The matcher uses this to avoid reading postings at all.

The documents are grouped in **cells** of 32. For each feature and each cell where it occurs, the
matcher keeps the most that the feature can add to the similarity of a document in that cell
(the greatest `weight / norm` among them). Summing those maxima over the query's features gives a
**bound** for the cell: no document in it can score higher. Before a block is read, the bounds of
its 256 cells are computed, and the postings of cells whose bound is below the floor are not read.

The bounds are only worth keeping when the cells are few compared to the postings — when a
feature's postings come in runs within the same cell, which is what a sorted corpus gives. When
there are more cells than 40% of the postings, the bounds would cost more to read than they save,
and the matcher does not make them: it counts the cells first, which takes a few milliseconds for
millions of documents. The synthetic corpus of the benchmark is in this case. On a sorted
corpus of 2.8 million real names they leave about 3% of the cells to read.

The bounds are made when the matcher of a large corpus is built or read back, take some
tens of milliseconds for millions of documents, and are not serialized.

A bound is a sum taken in another order than the similarity, so it can differ from it in the last
bits. The comparison with the floor allows a small margin, so that a cell is never skipped because
of rounding — the results are exactly those of the scan.

## The selection

The best `top_k` are kept in a binary heap with the worst on top. Documents are ordered by
similarity and then by position in the corpus, so the result does not depend on the order in
which they were offered — which is what lets the block scorer and the scan agree.
`find_with_ties` keeps, beside the heap, the documents as similar as its worst, and adds them at
the end, up to `at_most`.

## Where the time goes

On a corpus of names, most query time is in the postings of the few common n-grams (`ov_`, `ich`,
`and`, `_al`): each is in a large share of the documents. A document that shares only such n-grams
with the query is rarely a good match, and the floor and the cell bounds are what keep the matcher
from paying for all of them.
