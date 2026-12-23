# The inverted index

This chapter and the next describe how the matcher is built inside. Nothing here is needed to use
the crate; it is for those who want to know where the speed and the memory go, or to work on the
code (`src/lib.rs`; `src/split.rs` cuts a text into n-grams, `src/vectorizer.rs` learns the
vocabulary and counts them).

## What a matcher holds

| Part | What it is |
|---|---|
| `haystack` | the corpus strings, an `Arc<[Box<str>]>` — empty if the matcher does not keep them |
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

Building happens in `Builder::build` and `Builder::build_shared` (which `new` and `from_shared`
call):

1. **Counting**, a chunk of 65,536 documents at a time. `build` takes the chunk from its
   iterator, and after counting keeps the strings or drops them (`keep_haystack`); `build_shared`
   reads the chunks of the shared corpus. Each document is written out once, normalized, into a
   buffer of its worker thread — `_lets_get_rusty_` — and its n-grams are slices of that buffer:
   no string is made per n-gram. In three passes:
   - in parallel, each document's n-grams are looked up in the vocabulary as it was before the
     chunk, and become feature ids — or a mark, for an n-gram not in it yet;
   - in document order, the n-grams not found are entered into the vocabulary, from the prepared
     text of just the documents that have them (copied out of the buffer in the first pass). So the feature ids
     follow the first occurrence of each n-gram in the corpus, whatever the thread count; after
     the first chunk, few documents have an n-gram the vocabulary does not;
   - in parallel, each document's ids are sorted into its list.
2. **Document frequencies** are counted from those lists, and from them the idf of each feature.
3. **Norms** and **postings** are made directly from the counts and the idf, with no matrix in
   between. Since the documents are visited in order, each feature's list comes out sorted.

A document's feature list stores a feature `k` times if it occurs `k` times — nearly every count
is 1, so this is about half the size of `(feature, count)` pairs. These lists are the largest
thing the build holds, which is why the peak of a build is about twice the finished matcher.

The steps in 1 run on rayon's global pool; the rest is sequential.

## Serialization

With the `serde` feature, each flat array is written as one little-endian byte string, so a format
with a bytes type writes and reads it in one copy, into an array of its exact length — a matcher
read back holds no more memory than the one written out. `usize` values are always written as 8 bytes,
so a file is portable between 32- and 64-bit platforms. The cell bounds described in the next
chapter are not written; they are made again as the matcher is read.
