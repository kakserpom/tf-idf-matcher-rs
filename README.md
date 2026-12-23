# tf-idf-matcher

[![CI](https://github.com/kakserpom/tf-idf-matcher-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/kakserpom/tf-idf-matcher-rs/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/tf-idf-matcher.svg)](https://crates.io/crates/tf-idf-matcher)
[![Documentation](https://docs.rs/tf-idf-matcher/badge.svg)](https://docs.rs/tf-idf-matcher)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Book](https://img.shields.io/badge/book-guide-blue.svg)](https://kakserpom.github.io/tf-idf-matcher-rs/)

A lightweight Rust library for approximate string matching using [TF–IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
vectorization and cosine similarity. The matcher
converts strings into n‑gram [TF–IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf) vectors and computes similarity
scores to rank the closest matches in a corpus.

This project is heavily inspired by the Python package [tfidf-matcher](https://pypi.org/project/tfidf-matcher/).
The Rust implementation is more performant and more ergonomic.

**[The book](https://kakserpom.github.io/tf-idf-matcher-rs/)** is a guide to the crate: how
the scores come about, preparing the input, choosing the n-gram length, memory, threads, saving
an index, and how the matcher works inside.

---

## Features

- Generate n‑gram tokenization (configurable n‑gram length)
- Fit and transform a corpus of documents to sparse [TF–IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf) matrices
- Compute cosine similarity between query strings and the corpus
- Retrieve top‑k matches with confidence scores ∈ `[0,1]`
- Expose feature indices for deeper analysis
- A query equal to a document scores exactly 1, in whatever Unicode form either comes (NFKD,
  lowercase, `ß` as `ss`); punctuation separates words as whitespace does (`PUTIN, Vladimir` is
  `Putin Vladimir`)
- Choose how a query is weighted: by the idf of the corpus (the default) or by its counts alone,
  for a matcher that only picks candidates for another scorer
- Choose how text is split: n‑grams within words (the default; word order is not seen), across
  words too (some of the word order is kept), or over the whole string as the Python
  `tfidf_matcher` does (the same matches as that package, over 10 times as fast)
- Build without keeping the corpus strings, from an iterator a chunk at a time, so a large corpus
  read from a file is never in memory as a whole
- With the `serde` feature, write a fitted matcher out and read it back, so a large corpus is
  indexed once and not at every start (the inverted index goes out as byte strings; use a format
  with a bytes type, such as MessagePack or bincode)

## Installation

Add this crate to your `Cargo.toml`:

```toml
[dependencies]
tf-idf-matcher = "0.4"
```

## Quick Start

```rust
use tf_idf_matcher::{TFIDFMatcher, Needle};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Prepare a list of documents (corpus)
    let corpus = vec![
        "The quick brown fox".to_string(),
        "Rust programming language".to_string(),
        "Natural language processing".to_string(),
    ];

    // Build the matcher with 3‑gram tokenization
    let matcher = TFIDFMatcher::new(corpus, 3)?;

    // Find the best match for a single query
    let result = matcher.find("quick fox", 3)?;
    println!("Query: {}", result.needle);
    for entry in result.matches {
        println!(
            "  Match: {} (index {}) – confidence {:.2}",
            entry.haystack, entry.haystack_idx, entry.confidence
        );
    }

    // Or find matches for multiple queries
    let queries = vec!["rust lang", "natural NLP"];
    let results = matcher.find_many(queries, 2)?;
    for Needle { needle, matches } in results {
        println!("Query: {}", needle);
        for m in matches {
            println!("  {}: {:.2}", m.haystack, m.confidence);
        }
    }

    Ok(())
}
```

## API Overview

- `TFIDFMatcher::new(haystack: Vec<String>, ngram_length: usize)`  
  Creates a new matcher from a list of strings, using n‑gram TF-IDF vectorization.

- `TFIDFMatcher::from_shared(haystack: Arc<[Box<str>]>, ngram_length: usize)`  
  Creates a matcher over a corpus already held by another matcher (`shared_haystack()`), without
  copying it — e.g. bigram and trigram matchers over the same strings.

- `discard_haystack(&mut self)`  
  Drops the corpus strings, for callers that resolve matches by `haystack_idx` alone;
  `MatchEntry::haystack` is empty afterwards. To not hold them at all, build with
  `builder(n).keep_haystack(false)` (below).

- `TFIDFMatcher::builder(ngram_length)` → `Builder`  
  For the choices `new` makes by default; `.build(haystack)` or `.build_shared(arc)` builds the
  matcher.
  - `.keep_haystack(false)`: the matcher does not keep the corpus strings, and `build` never holds
    more of them than a chunk of 65,536 at a time — so a corpus read from a file is never in
    memory as a whole.
  - `.query_weighting(..)`: see `with_query_weighting` below.
  - `.splitting(splitting: Splitting)`: how the n‑grams are split: `Splitting::WithinWords`
    (the default — `Putin Vladimir` and `Vladimir Putin` are the same), `Splitting::AcrossWords`
    (also the n‑grams from one word into the next, so a document with the query's words in its
    order comes first) or `Splitting::WholeString` (as the Python `tfidf_matcher` splits, with
    the same matches). Chosen at the build and saved with the matcher. See
    [the book](https://kakserpom.github.io/tf-idf-matcher-rs/how-it-works.html#n-grams-across-words).

- `find(&self, needle: &str, top_k: usize)`  
  Returns a `Needle` containing the top‑`k` matches for a single query: by similarity, and of two
  documents of the same similarity the one earlier in the corpus first.

- `find_with_ties(&self, needle: &str, top_k: usize, at_most: usize)`  
  As `find`, with every document as similar to the query as the last of the top‑`k` — where the
  cut would run through documents of one similarity (the same words in another order, say), all
  of them are returned, up to `at_most` matches in all.

- `with_query_weighting(self, weighting: QueryWeighting)` / `set_query_weighting(&mut self, ..)`  
  How a query's n‑grams are weighted: `QueryWeighting::CorpusIdf` (the default — as a document's
  are, so a copy of a document scores 1) or `QueryWeighting::Count` (by their counts alone; the
  idf weighs in on the document's side only). The index is the same for either, and the choice is
  saved with the matcher. See
  [the book](https://kakserpom.github.io/tf-idf-matcher-rs/how-it-works.html#weighting-the-query-by-its-counts).

- `find_many(&self, needles: Vec<&str>, top_k: usize)`  
  Returns a vector of `Needle` structs, one per query string, in their order: `find` for each,
  so a query's matches do not depend on the other queries. The queries are searched in parallel
  on rayon's current pool.

- `features(&self, needle: &str)`  
  Returns the indices of active TF-IDF features for a given query.

## Large corpora

A query reads only the posting lists of its own n‑grams. Over a corpus of more than 32,768
documents they are read in cache-sized blocks, and the top‑`k` found so far set a floor that the
rest of the corpus must reach. Where the documents next to each other are alike — a **sorted**
corpus of names — the matcher keeps, for each n‑gram, the most it can add to a similarity within
each run of 32 documents; a run whose bound is below the floor is not read at all. On a sorted
corpus of 2.8 million names that leaves about 3% of the runs to read. The bounds are made at the
build, and again when a saved matcher is read (they are not serialized), and are kept only where
the corpus is in such an order that they pay.

The block is 4,096 documents. On a CPU where another size is faster, the build environment
variable `TFIDF_BLOCK_BITS` sets it as a power of two (for example in the `[env]` section of
`.cargo/config.toml`); `benches/block_sizes.sh` measures the sizes on your machine.

## Benchmarks

`cargo bench --bench names` times top-k retrieval over a large corpus of personal names — a
synthetic one of about a million documents by default — for names of the corpus slightly misspelt
(`hit`) and for names that are not in it (`miss`). One iteration is the whole set of 200
queries.

On an Apple M5 Pro (one thread, Rust 1.100, 0.4.2), the time of **one query**:

| Corpus | `hit`, top 30 | `hit`, top 70 | `miss`, top 30 | `miss`, top 70 |
|---|---:|---:|---:|---:|
| 19,989 names | 57 µs | 64 µs | 55 µs | 62 µs |
| 99,756 names | 91 µs | 102 µs | 82 µs | 92 µs |
| 985,694 names | 0.86 ms | 0.91 ms | 0.78 ms | 0.79 ms |

Building the matcher, and the heap it holds — with `new`, the corpus strings included, and with
`builder(3).keep_haystack(false)`, which never holds them. In brackets, the most heap the build
takes at once, beyond the input:

| Corpus | Build, 18 threads | Build, 1 thread | Matcher | w/o strings |
|---|---:|---:|---:|---:|
| 19,989 names (0.5 MB of text) | 12 ms | 17 ms | 2.5 MB (peak 5.6 MB) | 1.7 MB (peak 4.8 MB) |
| 99,756 names (2.3 MB) | 39 ms | 82 ms | 11.4 MB (peak 26 MB) | 7.4 MB (peak 23 MB) |
| 985,694 names (23 MB) | 0.25 s | 0.75 s | 110 MB (peak 254 MB) | 72 MB (peak 215 MB) |

```sh
cargo bench --bench names -- --save-baseline before   # then, after a change:
cargo bench --bench names -- --baseline before
```

| Variable | Meaning |
|---|---|
| `TFIDF_BENCH_DOCS` | size of the synthetic corpus (default 1,000,000) |
| `TFIDF_BENCH_CORPUS` | a corpus of your own: a file with one document per line |
| `TFIDF_BENCH_QUERIES` | queries of your own, one per line (else they are made from the corpus) |
| `TFIDF_BENCH_BUILD` | also time building the matcher |

## Contributing

Contributions, issues, and feature requests are welcome. Please open an issue or submit a pull request.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.
