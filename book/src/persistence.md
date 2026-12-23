# Saving and loading an index

With the `serde` feature, `TFIDFMatcher` implements `Serialize` and `Deserialize`. A large corpus
can then be indexed once — in a build step, or when the data changes — and loaded at every start
instead of being indexed again.

```toml
[dependencies]
tf-idf-matcher = { version = "0.4", features = ["serde"] }
rmp-serde = "1.3"
```

## Choosing a format

The index is a few long arrays of numbers, and the matcher writes each as a single byte string.
Use a format with a native bytes type — [MessagePack](https://crates.io/crates/rmp-serde),
[bincode](https://crates.io/crates/bincode), [CBOR](https://crates.io/crates/ciborium),
[postcard](https://crates.io/crates/postcard) — which copies such a string in one go. JSON and
other text formats work too, but write the bytes one number at a time and come out several times
larger.

## Writing and reading

```rust
use std::fs::File;
use std::io::{BufReader, BufWriter};
use tf_idf_matcher::TFIDFMatcher;

fn save(matcher: &TFIDFMatcher, path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = BufWriter::new(File::create(path)?);
    rmp_serde::encode::write(&mut file, matcher)?;
    Ok(())
}

fn load(path: &str) -> Result<TFIDFMatcher, Box<dyn std::error::Error>> {
    let file = BufReader::new(File::open(path)?);
    Ok(rmp_serde::from_read(file)?)
}
```

A matcher read back gives exactly the same results as the one written out, to the last bit of
every score, and holds as much memory: 114 MB for the million names, 75 MB without the strings
(see [Memory](memory.md)).

A matcher read back is ready to search. Some structures used for large corpora (see
[Scoring large corpora](internals-scoring.md)) are not saved; they are made again as the matcher
is read, where the corpus is in an order that they pay for — some tens of milliseconds for
millions of documents. Where it is not, the read only finds that out, in a few milliseconds.

The [query weighting](how-it-works.md#weighting-the-query-by-its-counts) and the
[splitting](how-it-works.md#n-grams-across-words) are saved with the matcher.

## Size and speed

For 985,694 names, with MessagePack:

| | File | Write | Read |
|---|---:|---:|---:|
| w/ strings | 96 MB | 0.05 s | 0.04 s |
| w/o strings | 71 MB | 0.04 s | 0.02 s |

Reading is about three times faster than building the matcher again on 18 cores (0.11 s), and
almost twenty times faster than on one (0.74 s). The file compresses well if size matters more than load time.

## Shared corpora

Each matcher writes its own copy of the corpus strings, and a matcher read back shares them with
no other. If you keep several matchers over one large corpus (see
[Memory and shared corpora](memory.md)), build them without the strings
([`keep_haystack(false)`](memory.md#building-without-the-strings)) or call `discard_haystack`
before writing them, store the strings once on your own, and look matches up by
`haystack_idx`. A matcher read back without the strings is as one built without them.

## Compatibility

The serialized form is an internal layout and can change between versions of the crate. Treat a
saved index as a cache: store the crate version with it, and build the index again from the
corpus when the version differs or the file cannot be read. A truncated file is rejected with
an error rather than read partly.

A file that still reads is not always still right. Up to 0.3.0 only whitespace separated words,
so an index built then holds the n-grams of `putin,` and `jean-pierre` as single words, while
queries are now split at the punctuation; and text was cut into n-grams before it was
normalized, so the n-grams of `é`, `ß` or `ﬁ` were not those made now. Build such an index again.
