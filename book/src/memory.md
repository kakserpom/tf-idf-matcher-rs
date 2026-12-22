# Memory and shared corpora

A matcher holds two things: the **index** (the n-gram vocabulary, the posting lists and the
document norms) and the **corpus strings**, which it needs only to fill in
`MatchEntry::haystack`.

For a corpus of names, the index takes about 73 bytes per document, and the strings their own
length plus 16 bytes each:

| Corpus | Text | Matcher | Index alone |
|---|---:|---:|---:|
| 19,989 names | 0.5 MB | 2.5 MB | 1.7 MB |
| 99,756 names | 2.3 MB | 11.4 MB | 7.4 MB |
| 985,694 names | 23 MB | 110 MB | 72 MB |

While it is being built, a matcher needs more: at most about 2.3 times its final size on top of
the input (253 MB for the million names). See [Performance](performance.md) for how these were
measured.

## Dropping the strings

If you identify matches by `haystack_idx` and keep the strings — or the records they come from —
yourself, the matcher's copy is redundant:

```rust
# use tf_idf_matcher::TFIDFMatcher;
# let corpus = vec!["Joe Biden", "Joseph Robinette Biden"];
let mut matcher = TFIDFMatcher::new(corpus, 3)?;
matcher.discard_haystack();

let result = matcher.find("joe biden", 2)?;
assert_eq!(result.matches[0].haystack, "");   // the string is gone
assert_eq!(result.matches[0].haystack_idx, 0); // the index is not
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

Searches work exactly as before; only `haystack` is empty. For the million names this saves
39 MB, a third of the matcher.

## Sharing a corpus between matchers

Matchers with different n-gram lengths over the same strings can share one copy of them. The
corpus is an `Arc<[Box<str>]>`; `shared_haystack` returns it and `from_shared` builds a matcher
over it without copying:

```rust
use std::sync::Arc;
use tf_idf_matcher::TFIDFMatcher;

let trigrams = TFIDFMatcher::new(vec!["Li Wei", "Lee Way"], 3)?;
let bigrams = TFIDFMatcher::from_shared(Arc::clone(trigrams.shared_haystack()), 2)?;
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

You can also start from an `Arc` of your own:

```rust
# use std::sync::Arc;
# use tf_idf_matcher::TFIDFMatcher;
let corpus: Arc<[Box<str>]> = ["Li Wei", "Lee Way"].iter().map(|&s| s.into()).collect();
let matcher = TFIDFMatcher::from_shared(Arc::clone(&corpus), 3)?;
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

`discard_haystack` on one matcher drops only that matcher's reference; the strings are freed once
every matcher holding them has discarded them (and you have dropped your own `Arc`).

## Memory per thread

Searching allocates nothing in the steady state: each thread keeps a small scratch area that is
reused from one query to the next. It is 12 bytes per document — at most 384 KiB — for a corpus
of up to 32,768 documents, and about 100 KiB for a larger one. The scratch area stays with the
thread until the thread ends.
