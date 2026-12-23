# Choosing the n-gram length

The second argument of `TFIDFMatcher::new` is the length of the n-grams. Lengths 2 and 3 are the
ones that make sense for names and other short strings; 3 is the usual default.

## Trigrams (3)

Each trigram is fairly specific, so a match requires a real resemblance. Unrelated strings that
share a frequent letter pair do not show up at all, and the lists are shorter and cleaner. A typo
breaks three trigrams, which in a short word is most of them.

## Bigrams (2)

Bigrams are more forgiving — a typo breaks only two of them, and short words keep more of their
signal — but almost any two strings share some bigram, so there are many weak matches. They are
also slower on a large corpus: a common bigram (`an`, `in`) is in a large share of the documents,
and a query has to read all of them.

The same queries against the same small corpus:

| Query | Document | Bigrams | Trigrams |
|---|---|---:|---:|
| `lee wei` | `Li Wei` | 0.63 | 0.49 |
| `lee wei` | `Lee Way` | 0.61 | 0.54 |
| `tolkein` | `John Ronald Reuel Tolkien` | 0.34 | 0.28 |
| `li wei` | `Lee Way` | 0.16 | — (no match) |
| `Putin Vladimir` | `J. R. R. Tolkien` | 0.13 | — (no match) |

Bigrams raise the scores of near matches and also produce matches that trigrams would not return
at all. With bigrams, the n-grams [across words](how-it-works.md#n-grams-across-words) are the
same as within words: no bigram runs from one word into the next.

## Longer n-grams

With 4 and more, a single typo breaks most n-grams of a short word, and the shortest words give
none at all: with 4-grams a one-letter word — an initial — is not seen by the matcher. They can
fit long strings with few errors — titles, addresses — but measure before choosing them.

## Using both

Two matchers can be built over one corpus without storing the strings twice (see
[Memory and shared corpora](memory.md)): search with trigrams first, and fall back to bigrams
when the trigram matches are weak, or combine the scores of both.

```rust
# use tf_idf_matcher::TFIDFMatcher;
# let corpus = vec!["Li Wei", "Lee Way"];
let trigrams = TFIDFMatcher::new(corpus, 3)?;
let bigrams = TFIDFMatcher::from_shared(trigrams.shared_haystack().clone(), 2)?;
# Ok::<(), tf_idf_matcher::MatcherError>(())
```
