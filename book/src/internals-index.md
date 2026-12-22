# The inverted index

This chapter and the next describe how the matcher is built inside. Nothing here is needed to use
the crate; it is for those who want to know where the speed and the memory go, or to work on the
code (`src/lib.rs`, `src/vectorizer.rs`).

## What a matcher holds

| Part | What it is |
|---|---|
| `haystack` | the corpus strings, an `Arc<[Box<str>]>` |
| vocabulary | n-gram → feature index, a `HashMap<String, usize>` |
| postings | for each feature, the documents that contain it and its weight in each |
| norms | the length `|d|` of each document's weight vector, an `f64` per document |

A search needs the vocabulary to turn the query into features, the postings of those features,
and the norms. It never looks at a document that shares no feature with the query.

## Postings

The postings are the bulk of the index and what a query reads, so they are stored compactly.
Feature `f`'s list is the range `offsets[f]..offsets[f + 1]` of flat arrays shared by all features,
its documents in ascending order.

**Documents as 16-bit offsets.** The corpus is divided into chunks of 65,536 documents. A posting
stores only the low 16 bits of its document (`u16`); each feature has a short directory of the
chunks it has documents in and where in its list each chunk starts. A list is read chunk by chunk,
adding the chunk's base to each offset.

**Weights as codes.** A posting's weight is the n-gram's count in the document times the
feature's idf. The idf is the same for the whole list, and the count is almost always 1, so a
feature has only a handful of distinct weights. Each feature keeps a table of them, and a
posting stores the index into that table: a `u8`, or a `u16` for the whole index if some feature
has more than 256 distinct weights (a document repeating one n-gram hundreds of times).

So a posting is usually **3 bytes** — against 16 for a plain `(u32, f64)` pair — and a query reads
about a fifth of the memory it otherwise would. The weights read back from the table are the very
same `f64` values, so the scores are not affected.

## Building

Building happens in `TFIDFMatcher::from_shared` (which `new` calls):

1. **Counting**, a chunk of 65,536 documents at a time. The documents of a chunk are turned into
   n-gram strings and normalized in parallel; their n-grams are entered into the vocabulary one
   after another in document order, so feature indices do not depend on the thread count; then
   each document is turned into a sorted list of feature ids, in parallel. The n-gram strings of
   the chunk are dropped before the next chunk: they are several times the size of the text, and
   holding all of them at once would be most of the memory a build needs.
2. **Document frequencies** are counted from those lists, and from them the idf of each feature.
3. **Norms** and **postings** are made directly from the counts and the idf, with no matrix in
   between. Since the documents are visited in order, each feature's list comes out sorted.

A document's feature list stores a feature `k` times if it occurs `k` times — nearly every count
is 1, so this is about half the size of `(feature, count)` pairs. These lists are the largest
thing the build holds, which is why the peak of a build is about twice the finished matcher.

The steps in 1 run on rayon's global pool; the rest is sequential.

## Serialization

With the `serde` feature, each flat array is written as one little-endian byte string, so a format
with a bytes type writes and reads it in one copy. `usize` values are always written as 8 bytes,
so a file is portable between 32- and 64-bit platforms. The cell bounds described in the next
chapter are not written; they are made again on the first search or by `prepare()`.
