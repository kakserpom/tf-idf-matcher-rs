# Introduction

`tf-idf-matcher` finds the strings of a corpus most like a given string. It is built for short
documents — personal and company names, addresses, product titles — and for corpora from a few
hundred strings to millions of them.

```rust
use tf_idf_matcher::TFIDFMatcher;

let matcher = TFIDFMatcher::new(["Vladimir Putin", "Volodymyr Zelensky", "Joe Biden"], 3)?;
let result = matcher.find("vladimr putn", 2)?;
assert_eq!(result.matches[0].haystack, "Vladimir Putin");
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

Each string is cut into overlapping character n-grams (`_vl`, `vla`, `lad`, …), the n-grams are
weighted by [TF–IDF](https://en.wikipedia.org/wiki/Tf%E2%80%93idf) so that the rare ones count for
more than the common ones, and the corpus is ranked by the
[cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity) of its strings to the query.
A misspelt letter breaks only the few n-grams that contain it, so a string with a typo, a dropped
letter, words in another order or an extra word still shares most of its n-grams with the
original.

## What it is good at

- **Typos and transliteration variants**: `Zelenskyy` / `Zelensky` / `Zelenskiy`.
- **Word order**: `PUTIN Vladimir` and `Vladimir Putin` are the same string to the matcher —
  or, [across words](how-it-works.md#n-grams-across-words), close strings, the same order first.
- **Partial matches**: `Joe Biden` against `Joseph Robinette Biden`.
- **Large corpora**: a query over a million names takes about a millisecond on one core, and
  queries can run on all cores at once.
- **Exact, reproducible results**: the matcher does not approximate. Every speed-up it uses gives
  the same matches, in the same order, as scoring every document would.

## What it is not

- It is not a full-text search engine. There is no query language, stemming, phrase search or
  field weighting; it compares whole strings.
- It does not know about phonetics (`Smith` / `Schmidt`), nicknames (`Bob` / `Robert`) or
  translations. Put such knowledge in front of it, by expanding the query or normalizing the
  corpus.
- The index is built once and does not change. To add or remove strings, build a new matcher.

## Origins

The crate is inspired by the Python package
[tfidf-matcher](https://pypi.org/project/tfidf-matcher/): the same approach — character n-grams,
TF–IDF and cosine similarity — in a fast, compact form for Rust. Built with
[`Splitting::WholeString`](how-it-works.md#the-whole-string-as-in-python), a matcher gives the
same matches as that package; see [the comparison](comparison.md).

## This book

- [Getting started](getting-started.md) and [Searching](searching.md) cover the API.
- [How matching works](how-it-works.md) explains where the scores come from — worth reading
  before choosing a threshold for "a match".
- [Preparing the input](preparing-input.md) and
  [Choosing the n-gram length](ngram-length.md) are about getting better matches.
- The chapters under *In production* cover memory, threads, saving an index and speed.
- *Internals* describes the data structures, for those who want to know why it is fast or want
  to work on the crate.

The API reference is on [docs.rs](https://docs.rs/tf-idf-matcher).
