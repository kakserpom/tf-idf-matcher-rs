# Performance

All figures are from an Apple M5 Pro (18 cores), Rust 1.100, `tf-idf-matcher` 0.4.0, on the
synthetic corpus of the `names` benchmark: personal names in the forms sanctions and PEP lists
use (`SURNAME, Given Patronymic`, `Given SURNAME`, …), sorted and deduplicated.

## Search

The time of one query, on one thread:

| Corpus | `listed`, top 30 | `listed`, top 70 | `clean`, top 30 | `clean`, top 70 |
|---|---:|---:|---:|---:|
| 19,989 names | 73 µs | 80 µs | 71 µs | 81 µs |
| 99,756 names | 111 µs | 119 µs | 101 µs | 108 µs |
| 985,694 names | 1.05 ms | 1.12 ms | 0.97 ms | 1.03 ms |

`listed` queries are names of the corpus with one letter changed; `clean` ones are made of words
of two different names and are most likely not in the corpus. The time grows less than in
proportion to the corpus: a query reads only the documents that share an n-gram with it, and the
matcher passes over many of those without computing a similarity (see
[Scoring large corpora](internals-scoring.md)).

A query runs on one thread. Queries on several threads run independently, each as fast as on its
own: on 18 threads the 200 queries of a million names take 19 ms, about 10,000 queries a second,
against 1.0 ms for each of them. See [Concurrency](concurrency.md).

For the same measurements of the Python `tfidf_matcher`, see
[Comparison with tfidf_matcher](comparison.md).

## Building

| Corpus | Build, 18 threads | Build, 1 thread | Matcher | Without the strings | Peak of the build | Peak, without the strings |
|---|---:|---:|---:|---:|---:|---:|
| 19,989 names (0.5 MB of text) | 12 ms | 17 ms | 2.5 MB | 1.7 MB | 5.6 MB | 4.8 MB |
| 99,756 names (2.3 MB) | 39 ms | 82 ms | 11.4 MB | 7.4 MB | 26 MB | 23 MB |
| 985,694 names (23 MB) | 0.25 s | 0.75 s | 110 MB | 72 MB | 254 MB | 215 MB |

- *Matcher*: the heap the built matcher holds, the corpus strings included.
- *Without the strings*: the same, built with `keep_haystack(false)` or after `discard_haystack`.
- *Peak of the build*: the most heap `TFIDFMatcher::new` holds at once, beyond its input.
- *Peak, without the strings*: the same for `builder(3).keep_haystack(false).build(..)`, which
  never copies the strings (see [Memory](memory.md#building-without-the-strings)).

Memory was measured with a counting global allocator, so it is the exact heap in use, without the
allocator's own overhead. Build times are the median of five builds, made without that allocator.

Loading a saved index instead of building it takes 0.04 s for the million names; see
[Saving and loading an index](persistence.md).

## Splitting

The [splitting](how-it-works.md#2-n-grams) changes the n-grams, and so the size of the index and
the time of a query. For the million names, with trigrams, on one thread:

| Splitting | Query, `listed` | Query, `clean` | Build, 18 threads | Index, saved without the strings |
|---|---:|---:|---:|---:|
| `WithinWords` (the default) | 1.00 ms | 0.91 ms | 0.27 s | 71 MB |
| `AcrossWords` | 1.03 ms | 0.91 ms | 0.26 s | 76 MB |
| `WholeString` | 0.74 ms | 0.63 ms | 0.24 s | 70 MB |

Across words, a name has one trigram more for each pair of words next to each other, so the index
is larger and a query reads a little more.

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
