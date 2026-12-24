# Concurrency

`TFIDFMatcher` is `Send + Sync`, and every search method takes `&self`. One matcher can be shared
by any number of threads with no locking.

## Many queries on all cores

[`find_many`](searching.md#find_many) searches a batch of queries on all cores, through
[rayon](https://crates.io/crates/rayon)'s global pool, and returns the results in the order of
the queries:

```rust
use tf_idf_matcher::TFIDFMatcher;

# let corpus = vec!["Vladimir Putin", "Joe Biden"];
# let queries = vec!["vladimr putn", "joe bidden"];
let matcher = TFIDFMatcher::new(corpus, 3).unwrap();

let best: Vec<Option<usize>> = matcher
    .find_many(queries, 1)
    .unwrap()
    .iter()
    .map(|result| result.matches.first().map(|m| m.haystack_idx))
    .collect();
```

To limit its threads, call it inside a pool of your own
(`rayon::ThreadPoolBuilder::new().num_threads(4).build()?.install(|| ...)`), or set
`RAYON_NUM_THREADS`. For queries that arrive one by one rather than as a batch, call `find` from
your own threads — see below; and to do more per query than the search, `par_iter` over the
queries with `find` in the closure does the same as `find_many`.

A query is a few microseconds to a millisecond of work on one thread, so there is no point
splitting one query across threads; spread the queries instead. More cores answer more queries
in the same time, not one query sooner: at a million names a query takes about 0.53 ms on any
number of threads, and 18 threads answer about 20,000 queries a second.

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

Building a matcher uses all cores through rayon's global pool: about 0.10 s for a million names
on 18 cores, against 0.67 s on one. To limit it, run the build inside a pool of your own
(`rayon::ThreadPoolBuilder::new().num_threads(4).build()?.install(|| ...)`) or set the
`RAYON_NUM_THREADS` environment variable.

## The first search

A matcher is ready once it is built or read back: nothing is left for the first search to make,
so it takes as long as any other, and searches that arrive together do not wait for one another.
(Up to 0.3.0 the first search of a large corpus made some structures the later ones use, and
`prepare()` made them ahead of it; `prepare()` now does nothing and is deprecated.)
