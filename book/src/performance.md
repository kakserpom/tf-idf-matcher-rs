# Performance

All figures are from an Apple M5 Pro (18 cores), Rust 1.100, `tf-idf-matcher` 0.4.2, on the
synthetic corpus of the `names` benchmark: personal names in the forms sanctions and PEP lists
use (`SURNAME, Given Patronymic`, `Given SURNAME`, …), sorted and deduplicated.

## Search

The time of one query, on one thread:

| Corpus | `hit`, top 30 | `hit`, top 70 | `miss`, top 30 | `miss`, top 70 |
|---|---:|---:|---:|---:|
| 19,989 names | 57 µs | 64 µs | 55 µs | 62 µs |
| 99,756 names | 91 µs | 102 µs | 82 µs | 92 µs |
| 985,694 names | 0.86 ms | 0.91 ms | 0.78 ms | 0.79 ms |

`hit` queries are names of the corpus with one letter changed; `miss` ones are made of words
of two different names and are most likely not in the corpus. The time grows less than in
proportion to the corpus: a query reads only the documents that share an n-gram with it, and the
matcher passes over many of those without computing a similarity (see
[Scoring large corpora](internals-scoring.md)).

A query runs on one thread. Queries on several threads run independently, each as fast as on its
own: on 18 threads the 200 queries of a million names take 16 ms, about 12,500 queries a second,
against 0.86 ms for each of them. `find_many` runs a batch that way. See
[Concurrency](concurrency.md).

For the same measurements of the Python `tfidf_matcher`, see
[Comparison with tfidf_matcher](comparison.md).

## Building

| Corpus | Build, 18 threads | Build, 1 thread | Matcher | w/o strings |
|---|---:|---:|---:|---:|
| 19,989 names (0.5 MB of text) | 12 ms | 17 ms | 2.5 MB (peak 5.6 MB) | 1.7 MB (peak 4.8 MB) |
| 99,756 names (2.3 MB) | 39 ms | 82 ms | 11.4 MB (peak 26 MB) | 7.4 MB (peak 23 MB) |
| 985,694 names (23 MB) | 0.25 s | 0.75 s | 110 MB (peak 254 MB) | 72 MB (peak 215 MB) |

- *Matcher*: the heap the matcher built with `TFIDFMatcher::new` holds, the corpus strings
  included; in brackets, the most heap its build holds at once, beyond its input.
- *w/o strings*: the same for `builder(3).keep_haystack(false).build(..)`, which never
  copies the strings (see [Memory](memory.md#building-without-the-strings)). A matcher that drops
  them after the build with `discard_haystack` holds as much, but its build peaks as with them.

Memory was measured with a counting global allocator, so it is the exact heap in use, without the
allocator's own overhead. Build times are the median of five builds, made without that allocator.

Loading a saved index instead of building it takes 0.04 s for the million names; see
[Saving and loading an index](persistence.md).

## Splitting

The [splitting](how-it-works.md#2-n-grams) changes the n-grams, and so the size of the index and
the time of a query. For the million names, with trigrams, on one thread:

| Splitting | Query, `hit` | Query, `miss` | Build, 18 threads | Index, saved w/o strings |
|---|---:|---:|---:|---:|
| `WithinWords` (the default) | 0.86 ms | 0.77 ms | 0.27 s | 71 MB |
| `AcrossWords` | 0.88 ms | 0.78 ms | 0.26 s | 76 MB |
| `WholeString` | 0.64 ms | 0.54 ms | 0.24 s | 70 MB |

Across words, a name has one trigram more for each pair of words next to each other, so the index
is larger and a query reads a little more.

## The block size

Over more than 32,768 documents, a query adds up its scores a block of documents at a time (see
[Scoring large corpora](internals-scoring.md#large-corpora-blocks)). Blocks of 4,096 documents are
the fastest on an Apple M5 Pro and as fast as any on an AMD EPYC 9554 (Zen 4), but another CPU
can differ. The block size is fixed when the crate is compiled, and the environment variable
`TFIDF_BLOCK_BITS` sets it as a power of two, from 5 to 16 (the default is 12). To measure the
sizes on your machine, in a checkout of the crate:

```sh
TFIDF_BLOCK_RANGE="10 11 12 13 14" benches/block_sizes.sh
```

It prints the time of a query for each size, twice over to show the noise. To build your
program with the size that wins, set the variable in its `.cargo/config.toml`:

```toml
[env]
TFIDF_BLOCK_BITS = "13"
```

Cargo rebuilds the crate when the value changes. The size applies to every matcher in the
program, and changes only the speed: the results are the same with any size.

## Running the benchmarks

```sh
cargo bench --bench names
```

One iteration is the whole set of 200 queries; divide by 200 for the time of one. To compare a
change against the code before it:

```sh
cargo bench --bench names -- --save-baseline before   # on the old code
cargo bench --bench names -- --baseline before        # on the new code
```

| Variable | Meaning |
|---|---|
| `TFIDF_BENCH_DOCS` | size of the synthetic corpus (default 1,000,000; fewer after deduplication) |
| `TFIDF_BENCH_CORPUS` | a corpus of your own: a file with one document per line |
| `TFIDF_BENCH_QUERIES` | queries of your own, one per line (otherwise they are made from the corpus) |
| `TFIDF_BENCH_BUILD` | also time building the matcher |

Results on a real corpus can differ from the synthetic one in both directions. In particular, the
synthetic names are too varied for the per-cell bounds described in
[Scoring large corpora](internals-scoring.md#skipping-cells) to pay off, so the benchmark does not
exercise them; on a real sorted list of 2.8 million names they leave about 3% of the cells to
read. Measure with `TFIDF_BENCH_CORPUS` on your own data before drawing conclusions.
