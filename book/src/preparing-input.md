# Preparing the input

The matcher lowercases and NFKD-normalizes text, and by default splits it into words on anything
that is not a letter or a digit (see [How matching works](how-it-works.md#1-normalization)). The rest is
up to you, and much of the quality of the matches comes from it. The rule for everything below:
**apply the same preparation to the corpus and to the queries.**

## Diacritics

NFKD keeps accents as separate combining characters, so `José Martí` and `Jose Marti` share only
some of their n-grams — 0.79 with trigrams. If an accent should not make a difference, remove the
combining marks:

```rust
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

fn fold(s: &str) -> String {
    s.nfkd().filter(|c| !is_combining_mark(*c)).collect()
}

assert_eq!(fold("José Martí"), "Jose Marti");
assert_eq!(fold("Ёлкин"), "Елкин");
```

This also folds `ё` into `е` and `й` into `и` — check whether that is what you want for your
language. Letters that are not a base letter with a mark (`ø`, `ł`, `æ`) are left as they are;
map them yourself if they should match `o`, `l`, `ae`. (`ß` the matcher already reads as `ss`.)

## Punctuation

The matcher treats punctuation and symbols as spaces: `PUTIN, Vladimir` is `PUTIN Vladimir`, and
`J. R. R. Tolkien` is `J R R Tolkien` (a similarity of 1 between the two). Over
[the whole string](how-it-works.md#the-whole-string-as-in-python) it does not: there only `,`
`-` `.` `/` are removed, and every other character is part of the n-grams.

Hyphens and apostrophes separate words too, so `Jean-Pierre` matches `Jean Pierre` and `O'Brien`
matches `O Brien`. If your data rather writes such names as one word — `Jeanpierre`, `OBrien` —
remove the hyphens and apostrophes yourself, from the corpus and the queries:

```rust
fn join_hyphenated(s: &str) -> String {
    s.chars().filter(|&c| c != '-' && c != '\'').collect()
}

assert_eq!(join_hyphenated("Jean-Pierre O'Brien"), "JeanPierre OBrien");
```

## Scripts

Strings in different scripts share no n-grams: `Путин` and `Putin` have a similarity of 0. If
queries and corpus can be in different scripts, transliterate both into one before matching.
Transliteration is ambiguous (`Зеленский` → `Zelensky`, `Zelenskiy`, `Zelenskyi`…), but the
n-gram matching takes care of the small differences between transliteration systems.

## Noise words

Words that occur in a large share of the corpus — `LLC`, `Ltd`, `Inc`, `Mr`, `the` — get a low
idf and matter little, but they still add to a string's length and can tip close comparisons.
Removing them from both sides usually helps, especially for company names.

## Several names per record

A record often has several names: aliases, other spellings, a maiden name. Index each name as a
document of its own, keep a table from document to record, and collapse the matches by record:

```rust
use std::collections::HashMap;
use tf_idf_matcher::TFIDFMatcher;

struct Person { id: u64, names: Vec<String> }

# let people = vec![Person { id: 1, names: vec!["Vladimir Putin".into(), "V. V. Putin".into()] }];
let mut corpus = Vec::new();
let mut owner = Vec::new(); // document index -> record id
for person in &people {
    for name in &person.names {
        corpus.push(name.clone());
        owner.push(person.id);
    }
}
let matcher = TFIDFMatcher::new(corpus, 3)?;

// The best score per record.
let mut best: HashMap<u64, f64> = HashMap::new();
for m in matcher.find("vladimir putin", 50)?.matches {
    let score = best.entry(owner[m.haystack_idx]).or_insert(0.0);
    *score = score.max(m.confidence);
}
# Ok::<(), tf_idf_matcher::MatcherError>(())
```

Ask for more matches (`top_k`) than the records you want, since one record can take several
places in the list.

## Order of the corpus

For a corpus of more than 32,768 documents, keeping it **sorted** can make searches faster: the
matcher can then pass over whole runs of similar documents that cannot make the top. The results
are the same in any order. See [Scoring large corpora](internals-scoring.md).
