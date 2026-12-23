# Limitations and FAQ

## Limits

- **Up to 4,294,967,295 documents** (`u32::MAX`). Building a matcher panics beyond that.
- **No changes after building.** There is no insert or delete: build a new matcher and swap it in
  (see [Concurrency](concurrency.md#replacing-a-matcher)). If only a few documents change between
  rebuilds, a small second matcher over the new ones, searched alongside the large one, avoids
  rebuilding the large one each time — note that the scores of the two are not directly
  comparable, since each has its own idf.
- **An n-gram with more than 65,536 distinct weights** in the corpus makes the build panic. That would
  take documents repeating one n-gram tens of thousands of times in different counts; it does not
  happen with names or other short text.

## Why do `Ivanov Petr` and `Petr Ivanov` tie?

By default word order is not seen: the n-grams that would span two words are left out. Use `find_with_ties`
to get all of the tied documents instead of the first in the corpus, or build the matcher with
[`Splitting::AcrossWords`](how-it-works.md#n-grams-across-words) to put the one in the query's
order first.

## Why is `Müller` far from `Muller`?

Accents are kept as separate characters after Unicode normalization. Strip them from the corpus
and the queries before matching; see [Preparing the input](preparing-input.md#diacritics).

## Why is the result empty?

The query has no n-gram in common with the corpus — for example, it is empty, or in another
script. `matcher.features(query).is_empty()` tells you this up front.

## Why does an exact copy not score 1?

The matcher was set to weight queries by their counts (`QueryWeighting::Count`). A copy is then
still the best match, but a little below 1. With the default weighting a copy scores exactly 1;
see [How matching works](how-it-works.md#weighting-the-query-by-its-counts).

## What confidence counts as a match?

It depends on your corpus and on what a wrong match costs you. Measure it on a sample of queries
with known answers; see [How matching works](how-it-works.md#what-the-numbers-look-like).

## Is the search approximate?

No. Every optimization the matcher uses is exact: it returns the same documents, in the same order,
with the same scores as comparing the query to every document would.

## Are the results deterministic?

Yes. The same corpus and query give the same matches in the same order — whatever the number of
threads, the other queries or the order they come in. Ties are broken by position in the
corpus.

## How does it compare to the Python `tfidf-matcher`?

The approach is the same — character n-grams, TF–IDF weights and cosine similarity — but by
default the scores differ: the Python package makes its n-grams over the whole string, across
words, and keeps more punctuation. To move from it without changing the results, build the
matcher with [`Splitting::WholeString`](how-it-works.md#the-whole-string-as-in-python): it then
gives the same matches with the same scores, and the old thresholds still hold.

The [comparison](comparison.md) measures both on the same data: speed, memory and how often each
finds the right name.
