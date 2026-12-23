# Comparison with tfidf_matcher

[tfidf_matcher](https://github.com/LouisTsiattalou/tfidf_matcher) is the Python package this crate
was inspired by. It does the same kind of matching with scikit-learn: a `TfidfVectorizer` over
character trigrams and a brute-force `NearestNeighbors` search by cosine distance.

Both were run on the same data: the corpora and the 200 + 200 queries of the
[`names` benchmark](performance.md), written to files and read by both.

| | |
|---|---|
| Machine | Apple M5 Pro, 18 cores |
| Rust | `tf-idf-matcher` 0.4.3, Rust 1.100, release build |
| Python | `tfidf_matcher` 0.3.0 (the latest release, the same code as on GitHub), Python 3.9.6, scikit-learn 1.6.1, NumPy 2.0.2, SciPy 1.13.1 |
| Corpora | 19,989, 99,756 and 985,694 synthetic names, sorted |
| Queries | 200 `hit` (a name of the corpus with one letter changed) and 200 `miss` (words of two different names), top 30 |

Below, **Rust** is this crate, `tf-idf-matcher`, and **Python** is `tfidf_matcher`.

## How the two differ

By default the two split a string into different n-grams, and so give different matches. Built
with [`Splitting::WholeString`](how-it-works.md#the-whole-string-as-in-python), Rust splits as
Python does, and — as its default query weighting is Python's — gives the same matches:

| | Python | Rust, by default | Rust, `WholeString` |
|---|---|---|---|
| N-grams | over the whole string, spaces included | within words, with `_` marking where a word starts and ends ([or across words too](how-it-works.md#n-grams-across-words)) | as Python |
| Word order | partly kept (n-grams across words) | ignored | as Python |
| Normalization | lowercase; `,` `-` `.` `/` removed | NFKD and lowercase, `ß` as `ss`, `ς` as `σ`; every character other than a letter or digit separates words | as Python, after NFKD and the same folding |
| Query weights | idf of the corpus | idf of the corpus ([or the counts alone](how-it-works.md#weighting-the-query-by-its-counts)) | as by default |
| Search | every document scored, as a sparse matrix product | inverted index; only documents sharing an n-gram, with pruning | as by default |
| API | `matcher(queries, corpus)` builds the index and answers all queries in one call | the index is built once and kept | as by default |

On the 1,800 queries below (600 at each size: `hit`, `miss`, and `hit` with the words in
another order) Rust with `WholeString` returns the same 30 documents with the same scores as
Python, for every query. What can still differ:

- **Text other than ASCII.** Python only lowercases it; Rust also brings it to NFKD and folds
  `ß` and `ς`, so that `é` written as one character and as `e` with an accent are the same — and
  counts any whitespace character as a space.
- **The order of equal scores.** Rust puts the document earlier in the corpus first, and keeps
  the earliest where the top 30 cut through equal scores; Python's order among them is that of
  its sort. [`find_with_ties`](searching.md#find_with_ties) returns all of them.

The tables below compare Rust's default with Python, and those of [the matches](#matches) have a
row for the whole string too. Its speed is Rust's: a query of a million names takes 0.45 ms on one thread,
against 0.55 ms within words and Python's 9.5 ms.

`matcher()` builds the index again on every call. To time the index and the queries separately,
its steps were run on their own, exactly as `matcher()` runs them.

## Search

A search of the crate runs on one thread: more cores do not make one query faster, they let
more queries run at once. So there are two figures — how long one query takes, and how many
queries a machine answers — and the second is shown as the time per query of a batch. Both are
for `hit` queries; `miss` ones are up to 12% faster on both sides.

### One query

| Corpus | Python | Rust |
|---|---:|---:|
| 19,989 | 1.7 ms | 0.022 ms |
| 99,756 | 6.3 ms | 0.066 ms |
| 985,694 | 59 ms | 0.55 ms |

The time from a query to its answer, as a service answering requests one by one sees it, on one
thread each.

- *Python*: one `kneighbors` call per query, with `n_jobs=1`. With `n_jobs=-1` (the package's
  setting) it is slower still — 15 to 74 ms — because starting the parallel workers costs more
  than the query.
- *Rust*: one `find`. A query is independent of the others, so it takes as long alone as in a
  batch.

### Many queries

The 200 queries answered as a batch: the time of the whole batch, divided by 200.

| Corpus | Python | Rust, 1 thread | Rust, 18 threads |
|---|---:|---:|---:|
| 19,989 | 0.19 ms | 0.022 ms | 0.003 ms |
| 99,756 | 0.76 ms | 0.066 ms | 0.008 ms |
| 985,694 | 9.5 ms | 0.55 ms | 0.051 ms |

- *Python*: all 200 queries in one `kneighbors` call, the way `matcher()` makes it. A batch is
  faster per query than one at a time, as one sparse matrix product does the work of many. The
  best of `n_jobs=-1` and `n_jobs=1` is shown; at a million names, `n_jobs=1` was the faster one
  (9.5 ms against 11.4 ms).
- *Rust, 1 thread*: the queries one after another — the same as one query, as there is no batch
  effect.
- *Rust, 18 threads*: the queries spread over 18 threads by `find_many`, each still on
  one thread. A query takes as long as on its own (0.55 ms at a million names), but 18 of them run
  at once: some 20,000 queries a second at a million names.

On a million names, one query takes 100 times less time than in Python. A batch takes 17 times
less on one thread and 190 times less on all cores.

## Building the index

| Corpus | Python | Rust, 1 thread | Rust, 18 threads |
|---|---:|---:|---:|
| 19,989 | 0.11 s | 0.02 s | 0.02 s |
| 99,756 | 0.48 s | 0.08 s | 0.03 s |
| 985,694 | 4.6 s | 0.76 s | 0.12 s |

Each figure is a single build in a fresh process, timed the same way for both; the medians of
repeated builds in [Performance](performance.md#building) are a little lower.

As one call of `matcher()` — building the index and answering the 200 queries — Python
takes 0.17 s, 0.69 s and 7.1 s. The same work takes Rust 0.014 s, 0.04 s and 0.22 s with
the queries on one thread.

## Memory

Two figures again: what the index holds while it serves queries, and the most a process takes
at once, which is reached while it builds the index or answers queries.

### The index

The heap held by what a search needs, once it is built:

| Corpus | Python | Python, w/ strings | Rust, w/o strings | Rust, w/ strings |
|---|---:|---:|---:|---:|
| 19,989 | 5.6 MB | 7.2 MB | 1.8 MB | 2.6 MB |
| 99,756 | 26 MB | 34 MB | 7.8 MB | 11.8 MB |
| 985,694 | 252 MB | 332 MB | 75 MB | 114 MB |

- *Python*: the fitted `TfidfVectorizer` and `NearestNeighbors`, measured with `tracemalloc`
  (which counts NumPy's arrays too). Nearly all of it is the TF-IDF matrix that
  `NearestNeighbors` keeps — its own copy of it, at 12 bytes per n-gram of a document: an `f64`
  value and an `i32` column. While `matcher()` runs it also holds the matrix it fitted, a second
  copy: 504 MB at a million names.
- *Python, w/ strings*: and the corpus as a list of Python strings, which a search needs to
  return them — 80 MB at a million names, as each `str` object takes some 60 bytes besides its
  text.
- *Rust*: the matcher, measured with a counting allocator (see
  [Performance](performance.md#building)); without the strings as
  [built without them](memory.md#building-without-the-strings) or read back so. A posting takes
  about 3 bytes (see [The inverted index](internals-index.md#postings)), and a string 16 bytes
  besides its text.

At a million names the index of Rust is 3.4 times smaller, and with the strings 2.9 times.

### The peak

The peak resident memory of a process that answers the 400 queries:

| Corpus | Python | Rust | Rust, w/o strings | Rust, loaded w/o strings |
|---|---:|---:|---:|---:|
| 19,989 | 298 MB | 13 MB | 12 MB | 6 MB |
| 99,756 | 914 MB | 49 MB | 38 MB | 16 MB |
| 985,694 | 5,739 MB | 372 MB | 270 MB | 122 MB |

- *Python* and *Rust*: the process reads the corpus, builds the index and answers the queries.
- *Rust, w/o strings*: the process builds the index from the file of the corpus, line by
  line, with [`keep_haystack(false)`](memory.md#building-without-the-strings), and answers the
  queries: it never holds the corpus as a whole.
- *Rust, loaded w/o strings*: the process loads an index that was built and saved
  ([with serde](persistence.md), MessagePack) after `discard_haystack()`, and answers the queries
  — the way a service would run, with the corpus strings kept elsewhere. It never holds the
  strings, and does not build. A process loading an index saved with the strings peaks at 7, 21
  and 184 MB: of the 250 MB saved at a million names, building elsewhere saves 188 MB and
  dropping the strings 62 MB.

`discard_haystack()` after the build does not lower the peak of a process that builds the index
itself: the peak is reached during the build, before the strings can be dropped.

About 160 MB of Python's figure is the Python interpreter with scikit-learn loaded, before
any data. Most of the rest is the search: `kneighbors` makes a dense row of distances to every
document for each query. At a million names, the build peaks at 584 MB of heap, a single query
brings the process to 1.5 GB, and a batch of 200 to 5.7 GB.

Rust's search memory does not grow with the corpus or the batch (see
[Memory](memory.md#memory-per-thread)); its peak is the build.

## Matches

For `hit` queries the right answer is known — the name the query was made from. How often each
puts it first, in the top 10 and in the top 30 (in <span class="lo">red</span>, a figure 2
points or more below the best of its corpus; in <span class="hi">green</span>, the best):

| Corpus | | First | Top 10 | Top 30 |
|---|---|---:|---:|---:|
| 19,989 | Python | 99.5% | 100% | 100% |
| | Rust | 99.5% | 100% | 100% |
| | Rust, whole string | 99.5% | 100% | 100% |
| 99,756 | Python | 99.5% | 100% | 100% |
| | Rust | 98.5% | 100% | 100% |
| | Rust, whole string | 99.5% | 100% | 100% |
| 985,694 | Python | <span class="hi">99.5%</span> | 100% | 100% |
| | Rust | <span class="lo">97.0%</span> | 99.5% | 100% |
| | Rust, across words | <span class="hi">99.5%</span> | 100% | 100% |
| | Rust, whole string | <span class="hi">99.5%</span> | 100% | 100% |

*Rust* is the default: n-grams within words, and the query weighted by the corpus idf. *Rust,
across words* is built with [`Splitting::AcrossWords`](how-it-works.md#n-grams-across-words): it
keeps the n-grams from one word into the next, but still marks the edges of words and splits at
punctuation, so it is not Python's splitting; at the smaller sizes it has 99.5% and 100% first,
and the right name in the top 10 for every query. *Rust, whole string* is built with
[`Splitting::WholeString`](how-it-works.md#the-whole-string-as-in-python), Python's splitting,
and has Python's figures: the same 30 documents with the same scores for every query. With
[`QueryWeighting::Count`](how-it-works.md#weighting-the-query-by-its-counts) Rust has 99.5%, 99.0%
and 97.0% first, and the right name in the top 10 for every query at all three sizes.

Both always have the right name in the top 30. At a million names, Rust puts it second or third
in five cases where Python has it first:

- In four, another name that shares the correctly spelt words of the query scores higher than the
  original with its misspelt word: for `Staikrud LeZEIALAOV`, `KHIALAOV Staikrud` (0.64) comes
  before `Staikrud LUZEIALAOV` (0.63). The original has n-grams the query lacks (`luz`, `uze`) —
  rare ones, which weigh much in its length — and the other name has fewer of them.
- In one, `Dmumor DAIOV` and `DAIOV Dmumor` tie exactly, since word order is not seen, and the one
  earlier in the corpus comes first; [`find_with_ties`](searching.md#find_with_ties) returns both.

The n-grams that run across words keep some of the word order for Python and help it in such
cases; built with `Splitting::AcrossWords`, Rust has them too, and puts the right name first for
199 of the 200 queries, as Python does. One more query, `VYeAOV Khykuolo`, neither puts first: Python has the right name fifth,
Rust fifteenth, after several names with the same given name and a surname ending in `-IAOV`.

Measured on 2,000 queries of the same kind rather than 200, Rust puts the right name first for
99.0% of them at 100,000 names and 94.9% at a million, and has it in the top 10 for 99.9% and
99.2%.

### Words in another order

The `hit` queries have their words in the order of the names they were made from, which is
what n-grams across words reward. With the first word of each query moved to the end
(`DAIOV Deumor` for `Dmumor DAIOV`, `Vladimir PUTIN` for `PUTIN, Vladimir`), as when a list
writes `SURNAME, Given` and the queries come as `Given SURNAME`:

| Corpus | | First | Top 10 | Top 30 |
|---|---|---:|---:|---:|
| 19,989 | Python | <span class="lo">94.0%</span> | 98.5% | 100% |
| | Rust | <span class="hi">99.5%</span> | 100% | 100% |
| | Rust, across words | 99.0% | 100% | 100% |
| | Rust, whole string | <span class="lo">94.0%</span> | 98.5% | 100% |
| 99,756 | Python | <span class="lo">86.0%</span> | 98.5% | 99.5% |
| | Rust | <span class="hi">98.5%</span> | 100% | 100% |
| | Rust, across words | <span class="hi">98.5%</span> | 100% | 100% |
| | Rust, whole string | <span class="lo">86.0%</span> | 98.5% | 99.5% |
| 985,694 | Python | <span class="lo">80.0%</span> | <span class="lo">90.5%</span> | <span class="lo">96.0%</span> |
| | Rust | <span class="hi">97.0%</span> | <span class="hi">99.5%</span> | <span class="hi">100%</span> |
| | Rust, across words | <span class="lo">92.0%</span> | 99.0% | <span class="hi">100%</span> |
| | Rust, whole string | <span class="lo">80.0%</span> | <span class="lo">90.5%</span> | <span class="lo">96.0%</span> |

Rust within words gives the same results as with the words in order: the n-grams are the same.
Across words it loses some of the first places, and still has every right name in the top 30.
Python loses more: at a million names the right name is not in its top 30 for 4% of the
queries.

### Agreement

The two agree on the best match for 97–100% of the `hit` queries, and for 43–68% of the `miss`
ones, which have no right answer and many near-equal candidates; their top 30 have 57–75% of
their documents in common.

## Summary

- **Speed.** On a million names Rust answers one query 100 times sooner, and a batch of queries
  17 times faster on one core and 190 times faster on all of them; the gap
  grows with the corpus, because it reads only the documents that share n-grams with the query
  while Python scores all of them. Python is closest in large batches on small
  corpora; for queries that come one at a time it is slowest.
- **Memory.** At a million names the index of Rust holds 3.4 times less than Python's (75 MB
  against 252 MB). A process that builds it and answers queries takes about 15 times less at its
  peak — almost 50 times less when it loads a saved index without the strings — and its memory
  does not grow with the batch.
- **Matches.** Comparable when the words come in the order of the corpus: both have the right
  answer in the top 30 every time, and Python puts it first a little more often on the largest
  corpus — as often as Rust built with n-grams across words. When the words come in another
  order, Python falls behind: at a million names it has the right name first for 80% of the
  queries, against 97% for Rust (92% across words).
- **Use.** `tfidf_matcher` is one function for a one-off job matching two lists in a notebook.
  `tf-idf-matcher` keeps the index, answers queries as they come, from many threads, and can save
  the index to disk.
