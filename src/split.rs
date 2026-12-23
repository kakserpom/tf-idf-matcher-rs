//! Cutting a text into the n-grams a matcher indexes and searches by.
//!
//! A text is first written out, normalized, into a buffer — the string whose windows of `n`
//! characters its n-grams are (see [`Splitter::prepare`]) — and its n-grams are then slices of
//! that buffer (see [`Splitter::ngrams`]): one buffer per text, reused from one text to the next,
//! and no string per n-gram.

use crate::Splitting;
use crate::vectorizer::Tokenizer;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// The n-grams of a matcher: their length and how a text is split into them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Splitter {
    pub(crate) n: usize,
    pub(crate) splitting: Splitting,
}

/// The characters of `text` as its n-grams are made of them: in NFKD, so that one string has the
/// same n-grams in whatever form it comes (`é` as one character or as `e` and an accent, `ﬁ` or
/// `fi`), lowercased, and with what lowercasing leaves of case folded: `ß` is `ss`, and the final
/// `ς` is `σ`.
pub(crate) fn normalized(text: &str) -> impl Iterator<Item = char> + '_ {
    text.nfkd().flat_map(char::to_lowercase).flat_map(|c| {
        let (first, second) = match c {
            'ß' => ('s', Some('s')),
            'ς' => ('σ', None),
            c => (c, None),
        };
        std::iter::once(first).chain(second)
    })
}

impl Splitter {
    /// Writes into `out` (cleared first) the string the n-grams of `text` are the windows of.
    ///
    /// Within and across words, that is the words of the normalized text — its runs of letters
    /// and digits, with the combining marks that go with them — each with a `_` before it, and a
    /// `_` after the last: `_lets_get_rusty_`. Whitespace, punctuation and symbols all separate
    /// words, so `PUTIN, Vladimir` and `Putin Vladimir` are the same two words, and so are
    /// `Jean-Pierre` and `Jean Pierre`; a combining mark with no letter before it (as of `¨`, a
    /// space and a diaeresis in NFKD) is left out, and a text without words is empty. Of the whole
    /// string, it is the normalized text without `,` `-` `.` `/`, with any whitespace character
    /// as a space.
    pub(crate) fn prepare(&self, text: &str, out: &mut String) {
        out.clear();
        if self.splitting == Splitting::WholeString {
            out.extend(normalized(text).filter_map(|c| match c {
                ',' | '-' | '.' | '/' => None,
                c if c.is_whitespace() => Some(' '),
                c => Some(c),
            }));
            return;
        }
        let mut in_word = false;
        for c in normalized(text) {
            if c.is_alphanumeric() || (in_word && is_combining_mark(c)) {
                if !in_word {
                    out.push('_');
                    in_word = true;
                }
                out.push(c);
            } else {
                in_word = false;
            }
        }
        if !out.is_empty() {
            out.push('_');
        }
    }

    /// The n-grams of `prepared` (as [`Self::prepare`] writes it): its windows of `n`
    /// characters, less — within words — the ones that run across two words (with a `_` inside).
    pub(crate) fn ngrams<'a>(&self, prepared: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        let n = self.n;
        let within_words = self.splitting == Splitting::WithinWords && n > 2;
        let starts = prepared.char_indices().map(|(at, _)| at);
        // Where each window ends: after its `n`-th character. None for `n` = 0 (`skip` of all).
        let ends = prepared
            .char_indices()
            .skip(n.wrapping_sub(1))
            .map(|(at, c)| at + c.len_utf8());
        starts
            .zip(ends)
            .map(|(start, end)| &prepared[start..end])
            // A `_` is one byte, and no byte of another character in UTF-8, so the bytes between
            // the window's first and last are searched: those of its inner characters, and the
            // continuation bytes of its first or the lead bytes of its last.
            .filter(move |ngram| {
                !(within_words && ngram.as_bytes()[1..ngram.len() - 1].contains(&b'_'))
            })
    }

    /// The n-grams of `text`, separated by spaces (with a space within an n-gram as `␣`).
    #[cfg(test)]
    pub(crate) fn ngram_string(&self, text: &str) -> String {
        let mut prepared = String::new();
        self.prepare(text, &mut prepared);
        self.ngrams(&prepared)
            .map(|ngram| ngram.replace(' ', "␣"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl Tokenizer for Splitter {
    fn prepare(&self, doc: &str, out: &mut String) {
        Splitter::prepare(self, doc, out);
    }

    fn for_each_token<'a>(&self, prepared: &'a str, f: impl FnMut(&'a str)) {
        self.ngrams(prepared).for_each(f);
    }
}
