# Getting started

## Installation

```toml
[dependencies]
tf-idf-matcher = "0.4"
```

To save a built index to disk and load it back, enable the `serde` feature (see
[Saving and loading an index](persistence.md)):

```toml
[dependencies]
tf-idf-matcher = { version = "0.4", features = ["serde"] }
```

## Building a matcher

A matcher is built from the corpus — anything that iterates over strings — and the n-gram length:

```rust
use tf_idf_matcher::TFIDFMatcher;

let corpus = vec![
    "Vladimir Putin".to_string(),
    "Volodymyr Zelensky".to_string(),
    "Joe Biden".to_string(),
    "Joseph Robinette Biden".to_string(),
];
let matcher = TFIDFMatcher::new(corpus, 3)?;
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

`&str`, `String` and anything else that is `Into<String>` will do. The matcher keeps the strings,
to return them with the matches. `3` — trigrams — is the usual choice; see
[Choosing the n-gram length](ngram-length.md).

Building takes time in proportion to the size of the corpus (about a quarter of a second per
million names on a modern machine, using all cores), so build a matcher once and keep it — or
[save it](persistence.md) and load it at the next start.

## Choices at build time

`new` makes three choices for you. `TFIDFMatcher::builder` makes them yours:

```rust
use tf_idf_matcher::{QueryWeighting, Splitting, TFIDFMatcher};

let matcher = TFIDFMatcher::builder(3)
    .splitting(Splitting::AcrossWords)       // default: Splitting::WithinWords
    .query_weighting(QueryWeighting::Count)  // default: QueryWeighting::CorpusIdf
    .keep_haystack(false)                    // default: true
    .build(["Vladimir Putin", "Joe Biden"])?;
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

| Choice | What it decides | See |
|---|---|---|
| `splitting` | how a string is cut into n-grams: within words, so that word order does not matter; across words too; or over the whole string, as the Python `tfidf_matcher` does | [N-grams](how-it-works.md#2-n-grams) |
| `query_weighting` | how a query's n-grams are weighted; it can also be changed later | [Weights](how-it-works.md#3-weights) |
| `keep_haystack` | whether the matcher keeps the corpus strings; without them a match is known by its index, and the build never holds the whole corpus | [Memory](memory.md#building-without-the-strings) |

The defaults suit most uses; the rest of this chapter keeps to them.

## Searching

```rust
# use tf_idf_matcher::TFIDFMatcher;
# let matcher = TFIDFMatcher::new(["Vladimir Putin", "Volodymyr Zelensky",
#     "Joe Biden", "Joseph Robinette Biden"], 3)?;
let result = matcher.find("joe bidden", 3)?;
for m in &result.matches {
    println!("{:<25} #{} {:.2}", m.haystack, m.haystack_idx, m.confidence);
}
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

```text
Joe Biden                 #2 0.94
Joseph Robinette Biden    #3 0.33
```

`find` returns a `Needle`: the query (`needle`) and up to `top_k` matches, best first. Each match
(`MatchEntry`) has:

| Field | Meaning |
|---|---|
| `haystack` | the matched string of the corpus |
| `haystack_idx` | its position in the corpus, as the matcher was built from it |
| `confidence` | the cosine similarity, from 0 to 1, rounded to two decimal places |

Only documents that share at least one n-gram with the query are returned, so there can be fewer
than `top_k` matches — none at all for a query with no n-gram in common with the corpus.

`haystack_idx` is how matches are usually tied back to your own records: keep your records in a
`Vec` in the same order as the corpus you gave the matcher, and look them up by index.

## Errors

The search and build functions return `Result<_, MatcherError>`, but `MatcherError` is an empty
enum: no error can actually happen today. The `Result` is kept so that a future version can add
real errors without breaking your code. You can use `?` or `.expect(...)` freely.

## Next steps

- [How matching works](how-it-works.md) — what a confidence of 0.73 means.
- [Searching](searching.md) — `find_with_ties`, `find_many`, `features`.
