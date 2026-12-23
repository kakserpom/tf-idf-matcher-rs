# How matching works

A query and a document are compared in four steps: both are normalized, cut into n-grams, turned
into weighted vectors, and the vectors compared by the angle between them.

## 1. Normalization

Each string is converted to Unicode [NFKD](https://unicode.org/reports/tr15/) and lowercased,
before it is cut into words and n-grams. NFKD splits accented letters into a base letter and a
combining mark (`é` → `e` + `◌́`) and turns compatibility characters into their plain forms
(`ﬁ` → `fi`, full-width `Ａ` → `A`, `²` → `2`). So a string has the same n-grams in whatever
Unicode form it comes — `é` as one character, or as `e` and an accent, as macOS writes file
names — and a copy of a document scores 1 either way.

Lowercasing leaves two distinctions of case, which are folded as well: `ß` is read as `ss`
(`Straße` is `STRASSE`), and the Greek final `ς` as `σ` (`Οδυσσευς` is `ΟΔΥΣΣΕΥΣ`).

The combining marks are **kept**: `José` is `jose` plus an accent character, and its n-grams
differ from those of `Jose`. See [Preparing the input](preparing-input.md#diacritics) for what to
do about it.

## 2. N-grams

By default, the string is split into **words**: runs of letters and digits, with the combining
marks that go with them. Everything else — whitespace, punctuation, symbols — separates words and is not part of
any n-gram, so `PUTIN, Vladimir`, `Putin Vladimir` and `putin-vladimir` are the same two words.
The words are joined with `_`, and `_` is added at both ends. With trigrams, `Lets get rusty`
becomes `_lets_get_rusty_` and gives

```text
_le let ets ts_   _ge get et_   _ru rus ust sty ty_
```

The `_` marks the start and the end of a word, so `_ru` says "a word starting with *ru*". The
n-grams that would run across two words (`s_g`) are left out — with bigrams there are none, as
`s_` and `_g` already end and start a word. So:

- **Word order does not matter.** `Putin Vladimir` and `Vladimir Putin` have the same n-grams.
- A word counts no matter where in the string it is.

A document is the *multiset* of its n-grams: an n-gram that occurs twice counts twice.

### N-grams across words

The n-grams that run across two words can be kept instead, by building the matcher with
`Splitting::AcrossWords`:

```rust
use tf_idf_matcher::{Splitting, TFIDFMatcher};

let matcher = TFIDFMatcher::builder(3)
    .splitting(Splitting::AcrossWords)
    .build(["Ivanov Petr", "Petr Ivanov"])?;
let found = matcher.find("IVANOV, Petr", 2)?;
assert_eq!(found.matches[0].haystack_idx, 0);  // the same order first
assert_eq!(found.matches[0].confidence, 1.0);
assert!(found.matches[1].confidence < 1.0);    // the other order a little below
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

`Lets get rusty` then gives `s_g` and `t_r` besides the n-grams above. They tie each word to the
next, so they keep some of the word order: a document with the query's words in the same order
gains on the others. This helps where a misspelt word leaves a query with little to tell the
right name from one that shares its other words (see [the comparison](comparison.md#matches)),
and costs where the order of the words differs between the corpus and the queries — `SURNAME,
Given` against `Given SURNAME` — although the other order still shares most of the n-grams.

### The whole string, as in Python

`Splitting::WholeString` splits as [tfidf_matcher](comparison.md), the Python package, does: the
text is not split into words, and nothing marks where they start and end. `,` `-` `.` `/` are
removed, and the n-grams are those of what is left, spaces and other characters included:
`Lets get` gives `let ets ts␣ s␣g ␣ge get`. A matcher built so gives the matches of that
package — on the 1,800 queries of [the comparison](comparison.md) the same 30 documents with the
same scores — so it can replace it without changing the results.

| | `WithinWords` (the default) | `AcrossWords` | `WholeString` |
|---|---|---|---|
| `Putin Vladimir` against `Vladimir Putin` | 1 | a little below 1 | further below |
| A misspelt word next to correctly spelt ones | the right name may come after others sharing those words | the right name is held up by the n-grams across its words | as across words |
| Punctuation | separates words | separates words | `,` `-` `.` `/` removed; the rest are characters of the n-grams (`O'Brien` has `o'b`) |
| The index, for names | | about 7% larger, as fast to search | about the same size, a quarter faster to search |

With bigrams `WithinWords` and `AcrossWords` are the same: no bigram runs across two words. The
splitting is chosen when the matcher is built — the index is made of it — and is saved with the
matcher.

`TFIDFMatcher::features` returns the n-grams of a query that the corpus also has (as feature
indices), which is useful to see why something did or did not match.

## 3. Weights

Each n-gram of the corpus is a dimension, and a string is a vector over them.

In a **document**, an n-gram's weight is its count times its *inverse document frequency*:

```text
weight = count × idf,   idf = ln((1 + N) / (1 + df)) + 1
```

where `N` is the number of documents in the corpus and `df` the number of them that contain the
n-gram. An n-gram found in every document gets an idf of 1; one found in a single document of a
million gets about 14.1. So `ich` or `ov_`, which half the names of a Russian list contain, say
little about which name it is, while `zel` says a lot.

A **query** is weighted the same way, with the idf of the corpus. N-grams the corpus does not
have are left out, as they cannot match anything. So:

- **An exact copy of a document scores 1** — and so does the same name written with other
  punctuation or (within words, the default) in another word order, since it has the same
  n-grams.
- **A query's scores depend only on the query and the corpus**, not on what else is searched at
  the same time.

### Weighting the query by its counts

With the idf on both sides, a rare n-gram counts twice over: once in the query, once in the
document. That is what makes a copy score exactly 1. The other choice is to weight a query by its
counts alone, so that the idf weighs in once, on the document's side:

```rust
use tf_idf_matcher::{QueryWeighting, TFIDFMatcher};

let matcher = TFIDFMatcher::new(["Vladimir Putin", "Joe Biden"], 3)?
    .with_query_weighting(QueryWeighting::Count);
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

| | `CorpusIdf` (the default) | `Count` |
|---|---|---|
| A query's n-gram weighs | its count × the idf of the corpus | its count |
| A copy of a document | scores exactly 1 | is the best match, a little below 1 |
| Rare n-grams | count twice over | count once |

Which one ranks better depends on the corpus. A misspelling makes n-grams of its own; where the
corpus has them, they are rare ones as a rule, and with `CorpusIdf` they weigh more against the
n-grams the query shares with the document it misspells. On the synthetic names of the
[benchmark](performance.md) the two rank alike: of 2,000 names of a million with a letter
changed, the right one is first for 94.95% with `CorpusIdf` and 95.00% with `Count`, and among
the first 30 for 99.60% and 99.55%. On a real list of names of people and companies, where a
short distinctive word stands next to common ones (`Hara Company`), `Count` kept a few misspelt
names among the first 30 that `CorpusIdf` did not. If the matcher is the first stage of a search —
it picks the candidates, something else scores them — measure both on your own data; if you
compare the confidence with a threshold, a copy scoring 1 is likely worth more.

The index is the same for either weighting, so the choice costs nothing, can be changed at any
time (`set_query_weighting`), and is saved with the matcher.

## 4. Similarity

The similarity of a query `q` and a document `d` is the cosine of the angle between their vectors:

```text
similarity = Σ q_f · d_f / (|q| · |d|)
```

summed over the n-grams `f` they share. It is 0 when they share nothing and 1 when the vectors
point the same way. Dividing by the norms makes it independent of length: a long document is not
favoured for having many n-grams.

`MatchEntry::confidence` is this number rounded to two decimal places. The ranking uses the exact
value, so two matches shown as `0.73` can still be in a definite order.

## What the numbers look like

On a small corpus, with trigrams and the defaults:

| Query | Document | Confidence |
|---|---|---:|
| `Vladimir Putin` | `Putin Vladimir` | 1.00 |
| `Vladimir Putin` | `Vladimir Vladimirovich Putin` | 0.83 |
| `vladimr putn` | `Vladimir Putin` | 0.73 |
| `joe bidden` | `Joe Biden` | 0.94 |
| `joe bidden` | `Joseph Robinette Biden` | 0.35 |
| `Jose Marti` | `José Martí` | 0.60 |

The scores depend on the corpus: the same pair can score differently in another corpus, because
the idf of their n-grams is different there. So a threshold that works ("treat 0.8 and above as a
match") has to be found on your own data — take a sample of queries whose right answers you know,
and look at where the right and wrong matches fall.
