# Memory and shared corpora

A matcher holds two things: the **index** (the n-gram vocabulary, the posting lists and the
document norms) and the **corpus strings**, which it needs only to fill in
`MatchEntry::haystack`.

For a corpus of names, the index takes about 76 bytes per document, and the strings their own
length plus 16 bytes each:

| Corpus | Text | Matcher | w/o strings |
|---|---:|---:|---:|
| 19,989 names | 0.5 MB | 2.6 MB | 1.8 MB |
| 99,756 names | 2.3 MB | 11.8 MB | 7.8 MB |
| 985,694 names | 23 MB | 114 MB | 75 MB |

While it is being built, a matcher needs more: at most about 2.2 times its final size on top of
the input (254 MB for the million names; 215 MB without the strings). See [Performance](performance.md) for how these were
measured.

## Building without the strings

If you identify matches by `haystack_idx` and keep the strings — or the records they come from —
yourself, the matcher's copy is redundant. Build it without one:

```rust
use std::io::{BufRead, BufReader};
use tf_idf_matcher::TFIDFMatcher;

# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let path = std::env::temp_dir().join("tf-idf-matcher-book-names.txt");
# std::fs::write(&path, "Joe Biden\nJoseph Robinette Biden\n")?;
let names = BufReader::new(std::fs::File::open(&path)?).lines();
let matcher = TFIDFMatcher::builder(3)
    .keep_haystack(false)
    .build(names.map_while(Result::ok))?;

let result = matcher.find("joe biden", 2)?;
assert_eq!(result.matches[0].haystack, "");   // no strings
assert_eq!(result.matches[0].haystack_idx, 0); // the line of the match
# Ok(())
# }
```

The strings are read a chunk of 65,536 at a time; each chunk is indexed and dropped, so the
corpus is never in memory as a whole. Searches work exactly as with the strings; only `haystack`
is empty. A process that builds the matcher of the million names from their file this way, and
answers the 400 queries of the benchmark, peaks at 266 MB, against 369 MB when it reads the
file into a `Vec<String>` and builds with `new`.

## Dropping the strings

A matcher built with the strings can drop them later:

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

For the million names this saves 39 MB, a third of the matcher — but only after it is built:
the strings were copied in and held through the build.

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
every matcher holding them has discarded them (and you have dropped your own `Arc`). A matcher
built with `TFIDFMatcher::builder(n).keep_haystack(false).build_shared(..)` reads the shared
strings for its build and does not keep a reference at all.

## Memory per thread

Searching allocates nothing in the steady state: each thread keeps a small scratch area that is
reused from one query to the next. It is 8 bytes per document, rounded up to a power of two — at
most 256 KiB — for a corpus of up to 32,768 documents, and about 70 KiB for a larger one. The scratch area stays with the
thread until the thread ends.
