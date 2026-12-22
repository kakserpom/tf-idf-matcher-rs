//! A small, self-contained TF-IDF vectorizer.
//!
//! This replaces the previous dependency on `linfa-preprocessing`. The matcher only ever used a
//! whitespace tokenizer with a `(1, 1)` n-gram range (the n-gram construction lives in
//! [`crate::TFIDFMatcher::text_into_ngrams`]), so the vectorizer boils down to: build a
//! token -> feature-index vocabulary, then map documents to a sparse TF-IDF matrix.
//!
//! The numerics follow linfa's defaults for the corpus:
//! * document strings are NFKD-normalized then lowercased before tokenizing (`normalize` +
//!   `convert_to_lowercase`);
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
use unicode_normalization::UnicodeNormalization;

/// Smooth inverse document frequency, matching linfa's `TfIdfMethod::Smooth`.
// Document counts and frequencies are small integers; f64 represents them exactly here.
/// One document's distinct features, ascending, with their counts.
///
/// Stored as the document's feature occurrences, ascending — a feature that occurs `k` times is
/// listed `k` times — and read as `(feature, count)` runs with [`counts`]. Nearly every count is
/// 1, so this is about half the size of explicit pairs, and the rows of a large corpus are the
/// largest thing building a matcher holds.
pub(crate) type CountRow = Box<[u32]>;

/// The `(feature, count)` pairs of a [`CountRow`], ascending by feature.
pub(crate) fn counts(row: &[u32]) -> impl Iterator<Item = (u32, u32)> + '_ {
    row.chunk_by(|a, b| a == b).map(|run| {
        (
            run[0],
            u32::try_from(run.len()).expect("a document of over 4G tokens"),
        )
    })
}

#[allow(clippy::cast_precision_loss)]
#[inline]
fn smooth_idf(n: usize, df: usize) -> f64 {
    ((1.0 + n as f64) / (1.0 + df as f64)).ln() + 1.0
}

/// NFKD-normalize then lowercase, matching linfa's `transform_string` with both `normalize` and
/// `convert_to_lowercase` enabled (the defaults the matcher relied on).
fn normalize_document(s: &str) -> String {
    s.nfkd().collect::<String>().to_lowercase()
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
            let normalized = normalize_document(doc.as_ref());
            for token in normalized.split_whitespace() {
                let next = vocabulary.len();
                vocabulary.entry(token.to_owned()).or_insert(next);
            }
        }
        Self { vocabulary }
    }

    /// Number of learned features (vocabulary size).
    /// The vocabulary of `docs` (as [`Self::fit`] builds it) and, per document, its distinct
    /// features in ascending order with their counts — the counts [`Self::transform`] weights by
    /// the smoothed idf — plus each feature's document frequency. Computed in parallel: each
    /// document is normalized once and counted independently; only the vocabulary, whose ids
    /// follow first occurrence in document order, is built sequentially.
    #[cfg(test)]
    pub(crate) fn fit_counts(docs: &[String]) -> (Self, Vec<CountRow>, Vec<usize>) {
        Self::fit_counts_with(docs.len(), |i| docs[i].clone())
    }

    /// [`Self::fit_counts`] over `n_docs` documents produced on demand: `doc(i)` is document `i`'s
    /// whitespace-separated tokens (before normalization).
    ///
    /// The documents are taken in order, a chunk at a time: a chunk's token strings are built in
    /// parallel, entered into the vocabulary in document order (so ids follow first occurrence
    /// exactly as when every document is at hand), counted in parallel, and dropped. A corpus's
    /// token strings are several times its text, so holding them all at once is most of what
    /// building a matcher would otherwise need.
    pub(crate) fn fit_counts_with(
        n_docs: usize,
        doc: impl Fn(usize) -> String + Sync,
    ) -> (Self, Vec<CountRow>, Vec<usize>) {
        use rayon::prelude::*;
        /// Documents per chunk: enough for the parallel passes to pay off, few enough that a
        /// chunk's strings stay a small fraction of the corpus.
        const CHUNK: usize = 1 << 16;

        let mut fitted = Self {
            vocabulary: HashMap::new(),
        };
        let mut rows: Vec<CountRow> = Vec::with_capacity(n_docs);
        let mut chunk_rows: Vec<CountRow> = Vec::new();
        let mut start = 0;
        while start < n_docs {
            let end = (start + CHUNK).min(n_docs);
            let normalized: Vec<String> = (start..end)
                .into_par_iter()
                .map(|i| normalize_document(&doc(i)))
                .collect();
            for tokens in &normalized {
                for token in tokens.split_whitespace() {
                    if !fitted.vocabulary.contains_key(token) {
                        let next = fitted.vocabulary.len();
                        fitted.vocabulary.insert(token.to_owned(), next);
                    }
                }
            }
            let vocabulary = &fitted.vocabulary;
            normalized
                .par_iter()
                .map(|tokens| {
                    let mut ids: Vec<u32> = tokens
                        .split_whitespace()
                        .filter_map(|token| vocabulary.get(token))
                        .map(|&id| u32::try_from(id).expect("vocabulary exceeds u32"))
                        .collect();
                    ids.sort_unstable();
                    ids.into_boxed_slice()
                })
                .collect_into_vec(&mut chunk_rows);
            rows.append(&mut chunk_rows);
            start = end;
        }
        let mut doc_freqs = vec![0usize; fitted.n_features()];
        for row in &rows {
            for (id, _) in counts(row) {
                doc_freqs[id as usize] += 1;
            }
        }
        (fitted, rows, doc_freqs)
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

    pub(crate) fn n_features(&self) -> usize {
        self.vocabulary.len()
    }

    /// The features of `doc` (whitespace-separated tokens, before normalization) that the
    /// vocabulary has, ascending, with their counts. Tokens it does not have are left out.
    pub(crate) fn feature_counts(&self, doc: &str) -> Vec<(usize, u32)> {
        let normalized = normalize_document(doc);
        let mut ids: Vec<usize> = normalized
            .split_whitespace()
            .filter_map(|token| self.vocabulary.get(token).copied())
            .collect();
        ids.sort_unstable();
        ids.chunk_by(|a, b| a == b)
            .map(|run| {
                (
                    run[0],
                    u32::try_from(run.len()).expect("a document of over 4G tokens"),
                )
            })
            .collect()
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
            let normalized = normalize_document(doc.as_ref());
            let mut touched: Vec<usize> = Vec::new();
            for token in normalized.split_whitespace() {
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
