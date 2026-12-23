# Searching

All search methods take `&self`, so one matcher can serve any number of searches, from any number
of threads (see [Concurrency](concurrency.md)).

## `find`

```rust
# use tf_idf_matcher::TFIDFMatcher;
# let matcher = TFIDFMatcher::new(["Vladimir Putin", "Putin Vladimir"], 3)?;
let result = matcher.find("vladimir putin", 10)?;
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

Returns up to `top_k` matches, ordered by similarity, best first.

**Ties go by the order of the corpus.** Of two documents with the same similarity, the one earlier
in the corpus comes first, and where `top_k` cuts through a group of equally similar documents,
the earliest of them are kept. The result depends only on the corpus and the query — not on
threads, on timing, or on which internal scoring method the matcher picks.

Documents with nothing in common with the query are never returned. `top_k = 0` and a query
with no n-gram the corpus knows (an empty string, `"xyz"` against a corpus of names) give an
empty list.

## `find_with_ties`

Ties are common with names: with the n-grams within words (the default), the same words in
another order have the same n-grams, so `Vladimir Putin` and `Putin Vladimir` always score the
same. With `find(.., 1)`, only the first of
them in the corpus is returned, and the other is lost for no reason but its position.

`find_with_ties` returns every document as similar as the last of the `top_k`:

```rust
# use tf_idf_matcher::TFIDFMatcher;
let matcher = TFIDFMatcher::new(
    ["Vladimir Putin", "Putin Vladimir", "Vladimir Vladimirovich Putin"],
    3,
)?;
let one = matcher.find("vladimir putin", 1)?;
assert_eq!(one.matches.len(), 1);

let tied = matcher.find_with_ties("vladimir putin", 1, 10)?;
assert_eq!(tied.matches.len(), 2); // both orders of the words
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

The third argument, `at_most`, caps the total: a corpus can hold thousands of equal strings
(think of a common name in a population register), and `at_most` keeps the result bounded. Past
the cap, the earliest in the corpus are kept, as with `find`. The result always has at least
`top_k` matches, when the corpus has that many.

## `find_many`

```rust
# use tf_idf_matcher::TFIDFMatcher;
# let matcher = TFIDFMatcher::new(["Vladimir Putin", "Joe Biden"], 3)?;
let results = matcher.find_many(vec!["vladimr putn", "joe bidden"], 5)?;
for needle in &results {
    println!("{}: {:?}", needle.needle, needle.matches.first().map(|m| m.haystack));
}
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

Searches several queries and returns one `Needle` per query, in the same order. It is the same
as calling `find` for each: a query's matches do not depend on the other queries.

`find_many` runs the queries one after another on the calling thread. To use several cores, call
`find` for each query in parallel:

```rust
use rayon::prelude::*;
# use tf_idf_matcher::TFIDFMatcher;
# let matcher = TFIDFMatcher::new(["Vladimir Putin", "Joe Biden"], 3).unwrap();
# let queries = vec!["vladimr putn", "joe bidden"];

let results: Vec<_> = queries
    .par_iter()
    .map(|q| matcher.find(q, 5).unwrap())
    .collect();
```

## Query weighting

By default a query's n-grams are weighted as a document's are, by the idf of the corpus, and a
copy of a document scores 1. `with_query_weighting(QueryWeighting::Count)` weights them by their
counts alone; it applies to `find`, `find_with_ties` and `find_many` alike. See
[How matching works](how-it-works.md#weighting-the-query-by-its-counts) for what changes and
when to choose it.

```rust
use tf_idf_matcher::{QueryWeighting, TFIDFMatcher};

let mut matcher = TFIDFMatcher::new(["Vladimir Putin", "Joe Biden"], 3)?;
assert_eq!(matcher.query_weighting(), QueryWeighting::CorpusIdf);
matcher.set_query_weighting(QueryWeighting::Count);
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

## `features`

```rust
# use tf_idf_matcher::TFIDFMatcher;
# let matcher = TFIDFMatcher::new(["Vladimir Putin"], 3)?;
let features: Vec<usize> = matcher.features("vladimr");
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

The indices of the query's n-grams that occur in the corpus. N-grams the corpus does not have are
not listed, so `features(q).is_empty()` tells you in advance that `q` can match nothing.

## Reading the results

`Needle` and `MatchEntry` borrow from the matcher and the query: `haystack` points into the
matcher's corpus, `needle` is the query you passed. A matcher built without the strings
([`keep_haystack(false)`](memory.md#building-without-the-strings)) or after `discard_haystack`
gives an empty `haystack`; `haystack_idx` is always there. Copy what you need (`haystack_idx`,
`haystack.to_owned()`) if the results must outlive either.

`Needle::debug_print` prints the matches as a table, for a quick look during development.
