//! A small, self-contained TF-IDF vectorizer.
//!
//! This replaces the previous dependency on `linfa-preprocessing`. The tokens are the n-grams of a
//! [`Tokenizer`] (the matcher's is [`crate::split::Splitter`]), so the vectorizer boils down to:
//! build a token -> feature-index vocabulary, and count each document's features.
//!
//! The IDF follows linfa's default for the corpus:
//! * the IDF uses the `Smooth` method, `ln((1 + n) / (1 + df)) + 1`, over the corpus.
//!
//! Only the vocabulary is kept. A query is turned into its [feature
//! counts](Vectorizer::feature_counts), which the matcher weights by the corpus's idf — derived
//! from its postings — so that a query equal to a document has the document's own vector.
//!
//! Because everything is owned plain data (`HashMap`, `Vec`), the vectorizer — and therefore
//! [`crate::TFIDFMatcher`] — is `Send + Sync`, which is what lets the matcher be shared across
//! threads.

#[cfg(test)]
use sprs::{CompressedStorage, CsMat, CsVec};
use std::collections::HashMap;

/// One document's distinct features, ascending, with their counts.
///
/// Stored as the document's feature occurrences, ascending — a feature that occurs `k` times is
/// listed `k` times — and read as `(feature, count)` runs with [`counts`]. Nearly every count is
/// 1, so this is about half the size of explicit pairs, and the rows of a large corpus are the
/// largest thing building a matcher holds.
pub(crate) type CountRow = Box<[u32]>;

/// The `(feature, count)` pairs of a [`CountRow`], or of any sorted features, ascending by
/// feature.
pub(crate) fn counts<T: Copy + PartialEq>(row: &[T]) -> impl Iterator<Item = (T, u32)> + '_ {
    row.chunk_by(|a, b| a == b).map(|run| {
        (
            run[0],
            u32::try_from(run.len()).expect("a document of over 4G tokens"),
        )
    })
}

/// Smooth inverse document frequency, matching linfa's `TfIdfMethod::Smooth`.
// Document counts and frequencies are small integers; f64 represents them exactly here.
#[allow(clippy::cast_precision_loss)]
#[inline]
fn smooth_idf(n: usize, df: usize) -> f64 {
    ((1.0 + n as f64) / (1.0 + df as f64)).ln() + 1.0
}

/// A fitted TF-IDF vectorizer holding only the learned vocabulary.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Vectorizer {
    /// Maps each token to its feature index. Insertion order defines the index; the exact ordering
    /// is irrelevant to cosine similarity as long as `fit` and `transform` agree.
    vocabulary: HashMap<String, usize>,
}

impl Vectorizer {
    /// Learns a vocabulary from `docs`. Each document is normalized and split on whitespace; every
    /// distinct token becomes a feature.
    /// The sequential reference for [`Self::fit_transform`]'s vocabulary.
    #[cfg(test)]
    pub(crate) fn fit<I, S>(docs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut vocabulary: HashMap<String, usize> = HashMap::new();
        for doc in docs {
            for token in doc.as_ref().split_whitespace() {
                let next = vocabulary.len();
                vocabulary.entry(token.to_owned()).or_insert(next);
            }
        }
        Self { vocabulary }
    }

    /// The vocabulary of `docs` (as [`Self::fit`] builds it) and, per document, its distinct
    /// features in ascending order with their counts — the counts [`Self::transform`] weights by
    /// the smoothed idf — plus each feature's document frequency.
    #[cfg(test)]
    pub(crate) fn fit_counts(docs: &[String]) -> (Self, Vec<CountRow>, Vec<usize>) {
        let mut fitting = Fitting::new(&Whitespace);
        for chunk in docs.chunks(3) {
            fitting.add(chunk);
        }
        fitting.finish()
    }

    /// The smoothed idf `transform` weights a count by, for `n_docs` documents and a feature in
    /// `df` of them.
    pub(crate) fn idf(n_docs: usize, df: usize) -> f64 {
        smooth_idf(n_docs, df)
    }

    /// [`Self::fit`] followed by [`Self::transform`] of the same documents, built from
    /// [`Self::fit_counts`] (the check that the two agree).
    #[cfg(test)]
    pub(crate) fn fit_transform(docs: &[String]) -> (Self, CsMat<f64>) {
        let (fitted, rows, doc_freqs) = Self::fit_counts(docs);
        let n_features = fitted.n_features();
        let n_docs = rows.len();
        let mut matrix = CsMat::empty(CompressedStorage::CSR, n_features);
        matrix.reserve_outer_dim_exact(n_docs);
        for row in rows {
            let indices: Vec<usize> = counts(&row).map(|(id, _)| id as usize).collect();
            let values: Vec<f64> = counts(&row)
                .map(|(id, count)| f64::from(count) * smooth_idf(n_docs, doc_freqs[id as usize]))
                .collect();
            let row = CsVec::new(n_features, indices, values);
            matrix = matrix.append_outer_csvec(row.view());
        }
        (fitted, matrix)
    }

    /// Number of learned features (vocabulary size).
    pub(crate) fn n_features(&self) -> usize {
        self.vocabulary.len()
    }

    /// The features of `tokens` that the vocabulary has, ascending, with their counts. Tokens it
    /// does not have are left out.
    pub(crate) fn feature_counts<'a>(
        &self,
        tokens: impl Iterator<Item = &'a str>,
    ) -> Vec<(usize, u32)> {
        let mut ids: Vec<usize> = tokens
            .filter_map(|token| self.vocabulary.get(token).copied())
            .collect();
        ids.sort_unstable();
        counts(&ids).collect()
    }

    /// Transforms `docs` into a `(n_docs, n_features)` sparse TF-IDF matrix (CSR).
    ///
    /// The IDF is derived from this batch: `n` is the number of documents passed in and each
    /// feature's document frequency is counted over those same documents. (The matcher weights
    /// a query by the corpus's idf instead; this is the reference the corpus side is checked
    /// against.)
    #[cfg(test)]
    pub(crate) fn transform<I, S>(&self, docs: I) -> CsMat<f64>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let n_features = self.n_features();

        // Dense scratch for per-document term counts, reset sparsely via `touched`.
        let mut counts = vec![0usize; n_features];
        let mut doc_freqs = vec![0usize; n_features];
        // Raw term-frequency rows (sorted feature index -> count), scaled by IDF once the whole
        // batch has been seen.
        let mut rows: Vec<(Vec<usize>, Vec<f64>)> = Vec::new();

        for doc in docs {
            let mut touched: Vec<usize> = Vec::new();
            for token in doc.as_ref().split_whitespace() {
                if let Some(&idx) = self.vocabulary.get(token) {
                    if counts[idx] == 0 {
                        touched.push(idx);
                    }
                    counts[idx] += 1;
                }
            }
            touched.sort_unstable();

            let mut indices = Vec::with_capacity(touched.len());
            let mut values = Vec::with_capacity(touched.len());
            for &idx in &touched {
                indices.push(idx);
                // Term frequency is a small count; the f64 cast is exact in practice.
                #[allow(clippy::cast_precision_loss)]
                values.push(counts[idx] as f64);
                doc_freqs[idx] += 1;
                counts[idx] = 0; // reset in place; `touched` is dropped next iteration
            }
            rows.push((indices, values));
        }

        let n_docs = rows.len();
        let mut matrix = CsMat::empty(CompressedStorage::CSR, n_features);
        matrix.reserve_outer_dim_exact(n_docs);
        for (indices, mut values) in rows {
            for (value, &col) in values.iter_mut().zip(indices.iter()) {
                *value *= smooth_idf(n_docs, doc_freqs[col]);
            }
            // `indices` is sorted ascending, satisfying CsVec's ordering invariant.
            let row = CsVec::new(n_features, indices, values);
            matrix = matrix.append_outer_csvec(row.view());
        }
        matrix
    }
}

/// How the documents are cut into tokens: each is written out once into a buffer, and its tokens
/// are slices of that buffer.
pub(crate) trait Tokenizer: Sync {
    /// Writes into `out` (cleared first) what the tokens of `doc` are cut from.
    fn prepare(&self, doc: &str, out: &mut String);
    /// Calls `f` with each token of `prepared` (as [`Self::prepare`] writes it), in order.
    fn for_each_token(&self, prepared: &str, f: impl FnMut(&str));
}

/// Documents per chunk of [`Fitting::add`]: enough for its parallel passes to pay off.
pub(crate) const CHUNK: usize = 1 << 16;

/// A vocabulary being learned, and the counts of the documents learned from, a chunk of
/// documents at a time (see [`Self::add`]). The vocabulary's ids follow the first occurrence of
/// each token in the order of the documents, whatever the chunks.
pub(crate) struct Fitting<'t, T: Tokenizer> {
    tokenizer: &'t T,
    vocabulary: HashMap<String, usize>,
    rows: Vec<CountRow>,
}

/// The documents [`Fitting::add`] learns from first, before any vocabulary.
const FIRST_STEP: usize = 1 << 10;

/// A token not in the vocabulary yet, in the ids of [`Fitting::add`].
const UNSEEN: u32 = u32::MAX;

impl<'t, T: Tokenizer> Fitting<'t, T> {
    pub(crate) fn new(tokenizer: &'t T) -> Self {
        Self {
            tokenizer,
            vocabulary: HashMap::new(),
            rows: Vec::new(),
        }
    }

    /// Learns from `docs`, the documents next in order. In parallel, each document is prepared
    /// into a buffer of its worker's and its tokens looked up in the vocabulary as it was before
    /// the chunk, and — its tokens all found — sorted into its row there and then; then, in the
    /// order of the documents, the tokens not found are entered in the vocabulary, from the
    /// prepared text of just the documents that have them; then, in parallel, those documents'
    /// ids are sorted into their rows. Nothing is kept of a document but its row.
    ///
    /// A row is allocated once, at its length, by the worker that fills it: the ids are
    /// gathered in a buffer of the worker's. (Growing a vector per document, and passing it on
    /// to another thread to be cut to its length, is several times slower with an allocator
    /// that locks a thread's memory against the others, as glibc's does.)
    ///
    /// # Panics
    /// Panics if the vocabulary would exceed `u32::MAX - 1` tokens.
    pub(crate) fn add<D: AsRef<str> + Sync>(&mut self, mut docs: &[D]) {
        // The first documents meet an empty vocabulary, and all of their tokens are entered
        // in it one document after another. So they are taken a few at first and then twice
        // as many each time: most of the vocabulary is learned from the few, and the many
        // find their tokens in it.
        let mut step = if self.rows.is_empty() {
            FIRST_STEP
        } else {
            docs.len()
        };
        while !docs.is_empty() {
            let (now, rest) = docs.split_at(step.min(docs.len()));
            self.add_at_once(now);
            docs = rest;
            step *= 2;
        }
    }

    /// [`Self::add`] of `docs` as one step.
    fn add_at_once<D: AsRef<str> + Sync>(&mut self, docs: &[D]) {
        use rayon::prelude::*;
        let tokenizer = self.tokenizer;
        let vocabulary = &self.vocabulary;
        // Per document: its ids — sorted, unless some are unseen — and then its prepared text.
        let mut seen: Vec<(CountRow, Option<Box<str>>)> = docs
            .par_iter()
            .map_init(
                || (String::new(), Vec::new()),
                |(prepared, ids), doc| {
                    tokenizer.prepare(doc.as_ref(), prepared);
                    ids.clear();
                    let mut unseen = false;
                    tokenizer.for_each_token(prepared, |token| {
                        ids.push(vocabulary.get(token).map_or_else(
                            || {
                                unseen = true;
                                UNSEEN
                            },
                            |&id| u32::try_from(id).expect("vocabulary exceeds u32"),
                        ));
                    });
                    if !unseen {
                        ids.sort_unstable();
                    }
                    (
                        Box::from(ids.as_slice()),
                        unseen.then(|| Box::from(prepared.as_str())),
                    )
                },
            )
            .collect();
        for (ids, prepared) in &mut seen {
            let Some(prepared) = prepared else {
                continue;
            };
            let mut ids = ids.iter_mut();
            let vocabulary = &mut self.vocabulary;
            tokenizer.for_each_token(prepared, |token| {
                let id = ids.next().expect("a document's tokens are the same twice");
                if *id == UNSEEN {
                    // Entered by an earlier document of the chunk, or new.
                    let found = vocabulary.get(token).copied().unwrap_or_else(|| {
                        let next = vocabulary.len();
                        vocabulary.insert(token.to_owned(), next);
                        next
                    });
                    *id = u32::try_from(found)
                        .ok()
                        .filter(|&id| id != UNSEEN)
                        .expect("vocabulary exceeds u32");
                }
            });
        }
        let mut rows: Vec<CountRow> = Vec::new();
        seen.into_par_iter()
            .map(|(mut ids, prepared)| {
                if prepared.is_some() {
                    ids.sort_unstable();
                }
                ids
            })
            .collect_into_vec(&mut rows);
        self.rows.append(&mut rows);
    }

    /// The vocabulary learned, the rows of the documents in order, and each feature's document
    /// frequency.
    pub(crate) fn finish(self) -> (Vectorizer, Vec<CountRow>, Vec<usize>) {
        use rayon::prelude::*;
        let n_features = self.vocabulary.len();
        // Counted a chunk of documents per task, and the chunks' counts added up.
        let doc_freqs = self
            .rows
            .par_chunks(CHUNK)
            .map(|rows| {
                let mut doc_freqs = vec![0usize; n_features];
                for row in rows {
                    for (id, _) in counts(row) {
                        doc_freqs[id as usize] += 1;
                    }
                }
                doc_freqs
            })
            .reduce(
                || vec![0usize; n_features],
                |mut sum, part| {
                    for (sum, part) in sum.iter_mut().zip(part) {
                        *sum += part;
                    }
                    sum
                },
            );
        (
            Vectorizer {
                vocabulary: self.vocabulary,
            },
            self.rows,
            doc_freqs,
        )
    }
}

/// Tokens separated by whitespace: the reference documents of the tests.
#[cfg(test)]
pub(crate) struct Whitespace;

#[cfg(test)]
impl Tokenizer for Whitespace {
    fn prepare(&self, doc: &str, out: &mut String) {
        out.clear();
        out.push_str(doc);
    }

    fn for_each_token(&self, prepared: &str, f: impl FnMut(&str)) {
        prepared.split_whitespace().for_each(f);
    }
}
