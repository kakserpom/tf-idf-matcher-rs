# Concurrency

`TFIDFMatcher` is `Send + Sync`, and every search method takes `&self`. One matcher can be shared
by any number of threads with no locking.

## Many queries on all cores

With [rayon](https://crates.io/crates/rayon):

```rust
use rayon::prelude::*;
use tf_idf_matcher::TFIDFMatcher;

# let corpus = vec!["Vladimir Putin", "Joe Biden"];
# let queries = vec!["vladimr putn", "joe bidden"];
let matcher = TFIDFMatcher::new(corpus, 3).unwrap();

let best: Vec<Option<usize>> = queries
    .par_iter()
    .map(|q| {
        let result = matcher.find(q, 1).unwrap();
        result.matches.first().map(|m| m.haystack_idx)
    })
    .collect();
```

A query is a few microseconds to a millisecond of work, so there is no point splitting one query
across threads; spread the queries instead.

## Sharing with `Arc`

In a server, put the matcher in an `Arc` and hand clones to the request handlers or worker
threads:

```rust
use std::sync::Arc;
use std::thread;
use tf_idf_matcher::TFIDFMatcher;

let matcher = Arc::new(TFIDFMatcher::new(vec!["Vladimir Putin", "Joe Biden"], 3).unwrap());

let handles: Vec<_> = ["vladimr putn", "joe bidden"]
    .into_iter()
    .map(|query| {
        let matcher = Arc::clone(&matcher);
        thread::spawn(move || {
            let result = matcher.find(query, 1).unwrap();
            result.matches.first().map(|m| m.haystack.to_owned())
        })
    })
    .collect();

for handle in handles {
    println!("{:?}", handle.join().unwrap());
}
```

The results borrow from the matcher, so convert them to owned values (`to_owned()`,
`haystack_idx`) before they leave the closure.

In an async server, a search is short enough to run directly in a handler for small corpora. For
large ones (around a millisecond per query) consider `spawn_blocking` or a rayon pool, so that a
burst of searches does not hold up the executor.

## Replacing a matcher

A matcher does not change after it is built. To pick up new data, build a new matcher in the
background and swap it in — for example with
[arc-swap](https://crates.io/crates/arc-swap), or an `RwLock<Arc<TFIDFMatcher>>` that is locked
only for the moment it takes to clone or replace the `Arc`. Searches in flight finish on the old
matcher, and it is freed when the last of them drops its `Arc`.

## Building

Building a matcher uses all cores through rayon's global pool: about 0.46 s for a million names
on 18 cores, against 1.40 s on one. To limit it, run the build inside a pool of your own
(`rayon::ThreadPoolBuilder::new().num_threads(4).build()?.install(|| ...)`) or set the
`RAYON_NUM_THREADS` environment variable.

## The first search of a large corpus

For a corpus of more than 32,768 documents, the first search makes some extra structures the
later ones use (see [Scoring large corpora](internals-scoring.md)) — some tens of milliseconds for
millions of documents. Searches that arrive at the same time wait for it. To take this out of the
first request, call `prepare()` after building or loading the matcher:

```rust
# use tf_idf_matcher::TFIDFMatcher;
# let matcher = TFIDFMatcher::new(vec!["Vladimir Putin"], 3).unwrap();
matcher.prepare();
```
