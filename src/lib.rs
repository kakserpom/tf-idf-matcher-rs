#![warn(clippy::pedantic)]
use sprs::{CsVec, CsVecView};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::cmp::Ordering::Equal;
use std::collections::BinaryHeap;
use std::sync::Arc;

#[cfg(feature = "serde")]
mod persist;
mod split;
mod vectorizer;
use split::Splitter;
use vectorizer::Vectorizer;

#[cfg(test)]
mod tests;

/// Error type returned by [`TFIDFMatcher`] operations.
///
/// The current implementation is infallible, so this type is uninhabited: an `Err` value can never
/// be constructed. It is kept so the public API stays fallible (`Result`-returning), preserving
/// source compatibility with call sites that use `?` or `.expect()` and leaving room to introduce
/// real error conditions later without another breaking change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatcherError {}

impl std::fmt::Display for MatcherError {
    fn fmt(&self, _f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {}
    }
}

impl std::error::Error for MatcherError {}
/// A single match result from the corpus.
#[derive(Debug, Clone)]
#[must_use]
pub struct MatchEntry<'a> {
    /// The matched string from the corpus.
    pub haystack: &'a str,
    /// Similarity score between 0.0 and 1.0.
    pub confidence: f64,
    /// Index of this match in the original corpus.
    pub haystack_idx: usize,
}

/// Container for query results, holding the original query and its matches.
#[derive(Debug, Clone)]
#[must_use]
pub struct Needle<'a> {
    /// The original query string.
    pub needle: &'a str,
    /// The top-k matches ranked by confidence.
    pub matches: Vec<MatchEntry<'a>>,
}

impl Needle<'_> {
    pub fn debug_print(&self) {
        for MatchEntry {
            haystack,
            confidence,
            haystack_idx,
        } in &self.matches
        {
            println!(
                "Needle: {:<15} | Haystack: {:<35} | Confidence: {:>5.2} | Haystack Index: {}",
                self.needle, haystack, confidence, haystack_idx
            );
        }
    }
}

/// How the n-grams of a query are weighted (see [`TFIDFMatcher::with_query_weighting`]). The
/// documents of the corpus are always weighted by the corpus's idf.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum QueryWeighting {
    /// As a document is: the n-gram's count times its idf in the corpus. A query equal to a
    /// document has a similarity of exactly 1 to it. The rare n-grams count twice over — in the
    /// query and in the document — so a misspelt query leans towards the documents that share
    /// the n-grams its misspelling made.
    #[default]
    CorpusIdf,
    /// By its count alone: the idf weighs in once, on the document's side. A copy of a document
    /// scores a little below 1 — the more below, the more its n-grams differ in rarity. For a
    /// matcher that only picks the candidates another scorer compares: on some corpora it keeps
    /// a misspelt name among the first where [`Self::CorpusIdf`] does not, on others the two
    /// rank alike.
    Count,
}

/// How a text is split into n-grams (see [`Builder::splitting`]). Either way the
/// text is split into words first, and `_` marks where each word starts and ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Splitting {
    /// N-grams within words only: `Lets get` gives `_le let ets ts_ _ge get et_`. The order of
    /// the words is not seen — `Ivanov Petr` and `Petr Ivanov` have the same n-grams — so a
    /// name matches whichever way round its words are written.
    #[default]
    WithinWords,
    /// Also the n-grams that run from one word into the next: `Lets get` gives, with trigrams,
    /// `s_g` besides. They keep some of the order of the words: a query in the order of the
    /// document gains on one in another order, and of two documents that share the query's
    /// words, the one with them in its order comes first. With bigrams the two are the same, as
    /// no bigram runs across two words.
    AcrossWords,
    /// As [tfidf_matcher](https://github.com/LouisTsiattalou/tfidf_matcher), the Python package,
    /// splits: the text is not split into words and nothing marks where they start and end; `,`
    /// `-` `.` `/` are removed, and the n-grams are those of the string as it is then, spaces and
    /// other characters included — `Lets get` gives `let ets ts␣ s␣g ␣ge get` (with `␣` for the
    /// space). For results that agree with that package's. The text is normalized as with the
    /// other splittings (where `tfidf_matcher` only lowercases it, which is the same for ASCII
    /// text), and any whitespace character counts as a space.
    WholeString,
}

/// Builds a [`TFIDFMatcher`] with choices [`TFIDFMatcher::new`] makes by default (see
/// [`TFIDFMatcher::builder`]).
#[derive(Debug, Clone)]
#[must_use = "a builder builds nothing until `build` or `build_shared`"]
pub struct Builder {
    ngram_length: usize,
    splitting: Splitting,
    query_weighting: QueryWeighting,
    keep_haystack: bool,
}

impl Builder {
    /// How the corpus and the queries are split into n-grams; by default
    /// [within words](Splitting::WithinWords). Chosen here for good: the index is made of it.
    pub fn splitting(mut self, splitting: Splitting) -> Self {
        self.splitting = splitting;
        self
    }

    /// How the n-grams of a query are weighted; by default [`QueryWeighting::CorpusIdf`]. It can
    /// be changed later (see [`TFIDFMatcher::set_query_weighting`]).
    pub fn query_weighting(mut self, weighting: QueryWeighting) -> Self {
        self.query_weighting = weighting;
        self
    }

    /// Whether the matcher keeps the corpus strings (by default it does). Without them, a match
    /// has an empty [`MatchEntry::haystack`] and is identified by [`MatchEntry::haystack_idx`],
    /// as after [`TFIDFMatcher::discard_haystack`] — but [`Self::build`] never holds more of the
    /// corpus than a chunk of 65,536 strings at a time, so a corpus read from a file, say, is
    /// never in memory as a whole.
    pub fn keep_haystack(mut self, keep: bool) -> Self {
        self.keep_haystack = keep;
        self
    }

    /// Builds the matcher of `haystack`. The strings are taken a chunk at a time: each chunk is
    /// indexed and then kept by the matcher, or dropped (see [`Self::keep_haystack`]).
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    ///
    /// # Panics
    /// Panics if the corpus contains more than `u32::MAX` documents (the inverted index stores
    /// document indices as `u32`).
    pub fn build<T>(
        self,
        haystack: impl IntoIterator<Item = T>,
    ) -> Result<TFIDFMatcher, MatcherError>
    where
        T: AsRef<str> + Into<String> + Sync,
    {
        use rayon::prelude::*;
        let splitter = self.splitter();
        let mut fitting = vectorizer::Fitting::new(&splitter);
        let mut kept: Vec<Box<str>> = Vec::new();
        let mut haystack = haystack.into_iter();
        loop {
            let chunk: Vec<T> = haystack.by_ref().take(vectorizer::CHUNK).collect();
            if chunk.is_empty() {
                break;
            }
            fitting.add(&chunk);
            if self.keep_haystack {
                // Copied on all cores: a million small allocations take one core as long as
                // the rest of a build takes all of them.
                kept.par_extend(chunk.par_iter().map(|s| Box::<str>::from(s.as_ref())));
            }
        }
        Ok(TFIDFMatcher::from_fitting(Arc::from(kept), fitting, &self))
    }

    /// Builds the matcher of a corpus shared with other matchers (see
    /// [`TFIDFMatcher::from_shared`]), without copying it. Where the strings are not kept, the
    /// matcher drops its reference to them once it is built.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    ///
    /// # Panics
    /// Panics if the corpus contains more than `u32::MAX` documents (the inverted index stores
    /// document indices as `u32`).
    #[must_use = "building a matcher is costly"]
    pub fn build_shared(self, haystack: Arc<[Box<str>]>) -> Result<TFIDFMatcher, MatcherError> {
        let splitter = self.splitter();
        let mut fitting = vectorizer::Fitting::new(&splitter);
        for chunk in haystack.chunks(vectorizer::CHUNK) {
            fitting.add(chunk);
        }
        let haystack = if self.keep_haystack {
            haystack
        } else {
            Arc::from(Vec::new())
        };
        Ok(TFIDFMatcher::from_fitting(haystack, fitting, &self))
    }

    fn splitter(&self) -> Splitter {
        Splitter {
            n: self.ngram_length,
            splitting: self.splitting,
        }
    }
}

/// A TF-IDF based string matcher for finding approximate matches in a corpus.
///
/// Retrieval uses an inverted index (`postings`: feature -> `[(doc, weight)]`) rather than a dense
/// scan of every document. A query touches only the documents that share at least one n-gram
/// feature with it, so cost scales with the query's posting lists — not the corpus size. This is
/// what keeps batch throughput from being bottlenecked on streaming the whole TF-IDF matrix per
/// query.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(from = "Saved"))]
pub struct TFIDFMatcher {
    /// The corpus; shared by the matchers built on it with [`Self::from_shared`].
    #[cfg_attr(feature = "serde", serde(with = "persist::corpus"))]
    haystack: Arc<[Box<str>]>,
    fitted: Vectorizer,
    /// Inverted index: for each feature (n-gram), the documents in which it occurs with their
    /// tf-idf weights.
    postings: Postings,
    #[cfg_attr(feature = "serde", serde(with = "persist::packed"))]
    haystack_norm: Vec<f64>,
    /// `haystack_norm` as `f32`s, each rounded down: half the bytes for the pass that tests
    /// every document against the floor (see `offer_past_floor`). Made from `haystack_norm`
    /// when the matcher is built and when it is read back, not saved.
    #[cfg_attr(feature = "serde", serde(skip))]
    low_norms: Vec<f32>,
    n_docs: usize,
    ngram_length: usize,
    /// Every posting weight is positive, so a document's running score is nonzero from its first
    /// posting on — the precondition of the blocked scorer (see `top_k_matches`).
    positive_weights: bool,
    /// How a query's n-grams are weighted. Absent from an index saved before it was a choice,
    /// which then weights them by the corpus's idf (read with `rmp-serde` or `serde_json`;
    /// bincode does not read such an index).
    #[cfg_attr(feature = "serde", serde(default))]
    query_weighting: QueryWeighting,
    /// How the corpus and the queries are split into n-grams.
    #[cfg_attr(feature = "serde", serde(default))]
    splitting: Splitting,
    /// The cell bounds of the blocked scorer (see [`Cells`]), made of the postings when the
    /// matcher is built and when it is read back (they are not saved); `None` for a corpus the
    /// blocked scorer does not search or they do not pay for.
    #[cfg_attr(feature = "serde", serde(skip))]
    cells: Option<Cells>,
}

/// A matcher as it is saved: [`TFIDFMatcher`] without what is made of the rest when it is read
/// back. Its fields are those `TFIDFMatcher` writes, in their order.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct Saved {
    #[serde(with = "persist::corpus")]
    haystack: Arc<[Box<str>]>,
    fitted: Vectorizer,
    postings: Postings,
    #[serde(with = "persist::packed")]
    haystack_norm: Vec<f64>,
    n_docs: usize,
    ngram_length: usize,
    positive_weights: bool,
    #[serde(default)]
    query_weighting: QueryWeighting,
    #[serde(default)]
    splitting: Splitting,
}

#[cfg(feature = "serde")]
impl From<Saved> for TFIDFMatcher {
    fn from(saved: Saved) -> Self {
        let cells = Cells::of(
            &saved.postings,
            &saved.haystack_norm,
            saved.n_docs,
            saved.positive_weights,
        );
        Self {
            haystack: saved.haystack,
            fitted: saved.fitted,
            postings: saved.postings,
            low_norms: lowered(&saved.haystack_norm),
            haystack_norm: saved.haystack_norm,
            n_docs: saved.n_docs,
            ngram_length: saved.ngram_length,
            positive_weights: saved.positive_weights,
            query_weighting: saved.query_weighting,
            splitting: saved.splitting,
            cells,
        }
    }
}

/// Per-thread scratch for the scan, reused across queries so scoring allocates nothing
/// steady-state: the scores, indexed by document, all 0.0 between searches. It is as long as a
/// power of two, so that a document masked with its length less one is within it (see
/// `top_k_matches_scan`).
#[derive(Default)]
struct ScoreScratch {
    scores: Vec<f64>,
}

/// The inverted index, feature-major and flattened. Within a feature the weights take only a
/// handful of values (a weight is the n-gram's count in the document times its idf), so each
/// posting stores its document and the index of its weight in the feature's own value table.
/// And a list is ascending, so its documents are stored as their low 16 bits, with a short
/// directory per feature of where each 65,536-document chunk begins. That is 3 bytes a posting
/// instead of 16 for `(u32, f64)`, which is most of the bytes a query reads.
#[derive(Debug, Clone)]
#[cfg_attr(test, derive(PartialEq))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Postings {
    /// `docs[offsets[f]..offsets[f + 1]]` (and the same range of `codes`) is feature `f`'s list,
    /// by ascending document; each entry is the document's low 16 bits (see `chunks`).
    #[cfg_attr(feature = "serde", serde(with = "persist::packed"))]
    offsets: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(with = "persist::packed"))]
    docs: Vec<u16>,
    /// `chunks[chunk_offsets[f]..chunk_offsets[f + 1]]` are the chunks feature `f` has documents
    /// in, ascending.
    #[cfg_attr(feature = "serde", serde(with = "persist::packed"))]
    chunk_offsets: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(with = "persist::packed"))]
    chunks: Vec<Chunk>,
    codes: Codes,
    /// `values[value_offsets[f]..value_offsets[f + 1]]` are feature `f`'s distinct weights.
    #[cfg_attr(feature = "serde", serde(with = "persist::packed"))]
    value_offsets: Vec<usize>,
    #[cfg_attr(feature = "serde", serde(with = "persist::packed"))]
    values: Vec<f64>,
}

/// The postings' weight indices: a byte each, unless some feature has more than 256 distinct
/// weights (a document repeating one n-gram hundreds of times), which takes two bytes each.
#[derive(Debug, Clone)]
#[cfg_attr(test, derive(PartialEq))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Codes {
    Narrow(#[cfg_attr(feature = "serde", serde(with = "persist::packed"))] Vec<u8>),
    Wide(#[cfg_attr(feature = "serde", serde(with = "persist::packed"))] Vec<u16>),
}

/// A range of [`Codes`].
#[derive(Clone, Copy)]
enum CodeSlice<'a> {
    Narrow(&'a [u8]),
    Wide(&'a [u16]),
}

impl CodeSlice<'_> {
    fn get(self, pos: usize) -> usize {
        match self {
            CodeSlice::Narrow(codes) => usize::from(codes[pos]),
            CodeSlice::Wide(codes) => usize::from(codes[pos]),
        }
    }
}

/// Documents per chunk of a posting list: the range of the stored low bits.
const CHUNK_BITS: u32 = 16;

/// A run of a feature's postings whose documents share their high bits.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(test, derive(PartialEq))]
struct Chunk {
    /// The documents' high bits: `document >> CHUNK_BITS`.
    id: u32,
    /// Where the run begins in the feature's list (it ends where the next chunk begins).
    start: u32,
}

/// One feature's postings (see [`Postings`]).
#[derive(Clone, Copy)]
struct PostingList<'a> {
    /// The documents' low bits.
    docs: &'a [u16],
    chunks: &'a [Chunk],
    codes: CodeSlice<'a>,
    values: &'a [f64],
}

impl PostingList<'_> {
    /// The list's positions in chunk `index` of `chunks`.
    #[inline]
    fn chunk_range(&self, index: usize) -> std::ops::Range<usize> {
        let end = self
            .chunks
            .get(index + 1)
            .map_or(self.docs.len(), |next| next.start as usize);
        self.chunks[index].start as usize..end
    }

    /// `q_weight * weight` for each of the feature's weights — the products the scorers add, so
    /// a posting's contribution is the same `f64` as with its weight stored inline — and 0.0 after
    /// them up to a power of two, for [`masked`].
    fn products(&self, q_weight: f64) -> Vec<f64> {
        let mut products: Vec<f64> = self
            .values
            .iter()
            .map(|&d_weight| q_weight * d_weight)
            .collect();
        products.resize(products.len().next_power_of_two(), 0.0);
        products
    }
}

/// Products as [`PostingList::products`] makes them, and the mask to index them with: a weight's
/// code masked with it is the same — it is below the number of weights — and the compiler sees
/// it is within them, which it then indexes with no bounds check.
fn masked(products: &[f64]) -> (&[f64], usize) {
    let mask = products.len().saturating_sub(1);
    (&products[..=mask], mask)
}

#[cfg(test)]
impl<'a> PostingList<'a> {
    /// The documents, ascending, each with its position in the list.
    fn documents(self) -> impl Iterator<Item = (usize, u32)> + 'a {
        (0..self.chunks.len()).flat_map(move |index| {
            let base = self.chunks[index].id << CHUNK_BITS;
            self.chunk_range(index)
                .map(move |pos| (pos, base | u32::from(self.docs[pos])))
        })
    }
}

/// The features of one chunk of documents — those of the same high bits — and how many of its
/// documents each is in: the first step of [`Postings::from_rows`].
struct ChunkCounts {
    /// The features with a document in the chunk, ascending.
    features: Vec<u32>,
    /// The number of the chunk's documents with each of `features`.
    counts: Vec<usize>,
}

impl ChunkCounts {
    /// Of `rows`, the documents of one chunk; `scratch` is a zero per feature on entry and on
    /// return.
    fn of(rows: &[vectorizer::CountRow], scratch: &mut [usize]) -> Self {
        for row in rows {
            for (id, _) in vectorizer::counts(row) {
                scratch[id as usize] += 1;
            }
        }
        let (mut features, mut counts) = (Vec::new(), Vec::new());
        for (feature, count) in scratch.iter_mut().enumerate() {
            if *count > 0 {
                // Feature ids are `u32` (the rows hold them so).
                #[allow(clippy::cast_possible_truncation)]
                features.push(feature as u32);
                counts.push(std::mem::take(count));
            }
        }
        Self { features, counts }
    }
}

/// Where one chunk's postings of one feature go: their place in the feature's list, and the
/// parts of [`Postings::docs`] and of the codes that are theirs.
type ChunkSlot<'p> = (usize, &'p mut [u16], &'p mut [u16]);

/// A posting's count too great for the `u16` it is first written as, by its feature and its
/// place in the feature's list.
type LargeCount = ((u32, usize), u32);

/// What [`Postings::from_rows`] makes of a range of features, besides their codes.
#[derive(Default)]
struct FeatureWeights {
    /// The features' weights one after another, and where each feature's end.
    values: Vec<f64>,
    value_ends: Vec<usize>,
    max_code: u16,
}

impl FeatureWeights {
    /// The weight tables of the features `features`, whose `codes` — one feature's after
    /// another's, `offsets` being [`Postings::offsets`] — hold each posting's count on entry
    /// (or `u16::MAX` for one in `large`), and its weight's code on return.
    fn encode(
        features: std::ops::Range<usize>,
        mut codes: &mut [u16],
        offsets: &[usize],
        large: &[LargeCount],
        weight: &(impl Fn(u32, u32) -> f64 + Sync),
    ) -> Self {
        let mut weights = Self::default();
        for feature in features {
            // Feature ids are `u32` (the rows hold them so).
            #[allow(clippy::cast_possible_truncation)]
            let id = feature as u32;
            let (feature_codes, rest) = codes.split_at_mut(offsets[feature + 1] - offsets[feature]);
            codes = rest;
            let table_start = weights.values.len();
            for (at, code) in feature_codes.iter_mut().enumerate() {
                let count = match *code {
                    u16::MAX => large
                        .binary_search_by_key(&(id, at), |&(key, _)| key)
                        .map_or(u32::from(u16::MAX), |found| large[found].1),
                    count => u32::from(count),
                };
                let w = weight(id, count);
                // Distinct by bit pattern, so every weight is reproduced exactly.
                let found = weights.values[table_start..]
                    .iter()
                    .position(|v| v.to_bits() == w.to_bits())
                    .unwrap_or_else(|| {
                        weights.values.push(w);
                        weights.values.len() - 1 - table_start
                    });
                *code = u16::try_from(found).expect("an n-gram with over 65,536 distinct weights");
                weights.max_code = weights.max_code.max(*code);
            }
            weights.value_ends.push(weights.values.len());
        }
        weights
    }
}

/// Features per task of the last step of [`Postings::from_rows`].
const FEATURES_PER_TASK: usize = 64;

impl Postings {
    /// The postings of documents given as rows of `(feature, count)`, ascending by feature, with
    /// `doc_freqs[feature]` documents per feature and a posting's weight `weight(feature, count)`.
    /// The rows are transposed: a feature's documents come out ascending, and its weight table in
    /// the order its weights first appear.
    ///
    /// On all cores, with no array besides the postings' own. Each chunk of documents counts
    /// its postings per feature ([`ChunkCounts`]); that tells where in the arrays each chunk's
    /// postings of each feature go, and the arrays are cut into those places; each chunk then
    /// writes its documents into its own places, with their counts for codes; and at last the
    /// counts of each feature are turned into the codes of its weights, a range of features per
    /// task.
    fn from_rows(
        rows: Vec<vectorizer::CountRow>,
        doc_freqs: &[usize],
        weight: impl Fn(u32, u32) -> f64 + Sync,
    ) -> Self {
        use rayon::prelude::*;
        let n_features = doc_freqs.len();
        u32::try_from(rows.len()).expect("corpus exceeds u32");
        let parts: Vec<ChunkCounts> = rows
            .par_chunks(1 << CHUNK_BITS)
            .map_init(
                || vec![0usize; n_features],
                |scratch, rows| ChunkCounts::of(rows, scratch),
            )
            .collect();
        let total = parts.iter().flat_map(|part| &part.counts).sum();
        let mut docs = vec![0u16; total];
        let mut codes = vec![0u16; total];
        let (offsets, chunk_offsets, chunks, slots) =
            Self::places(&parts, doc_freqs, &mut docs, &mut codes);

        let mut large: Vec<LargeCount> = rows
            .par_chunks(1 << CHUNK_BITS)
            .zip(&parts)
            .zip(slots)
            .map_init(
                || vec![0u32; n_features],
                |slot_of, ((rows, part), slots)| Self::fill(rows, part, slots, slot_of),
            )
            .flatten()
            .collect();
        large.sort_unstable();
        // A million small allocations, freed on all cores.
        rows.into_par_iter().for_each(drop);

        // The codes cut into the parts of the tasks' features.
        let mut tasks = Vec::with_capacity(n_features.div_ceil(FEATURES_PER_TASK));
        let mut codes_left = codes.as_mut_slice();
        for first in (0..n_features).step_by(FEATURES_PER_TASK) {
            let end = (first + FEATURES_PER_TASK).min(n_features);
            let (task_codes, rest) = codes_left.split_at_mut(offsets[end] - offsets[first]);
            codes_left = rest;
            tasks.push((first..end, task_codes));
        }
        let weights: Vec<FeatureWeights> = tasks
            .into_par_iter()
            .map(|(features, codes)| {
                FeatureWeights::encode(features, codes, &offsets, &large, &weight)
            })
            .collect();
        let mut max_code = 0u16;
        let mut value_offsets = Vec::with_capacity(n_features + 1);
        value_offsets.push(0usize);
        let mut values = Vec::with_capacity(weights.iter().map(|part| part.values.len()).sum());
        for part in weights {
            max_code = max_code.max(part.max_code);
            let base = values.len();
            value_offsets.extend(part.value_ends.iter().map(|end| base + end));
            values.extend(part.values);
        }
        let codes = if u8::try_from(max_code).is_ok() {
            // Narrowed in place: `into_iter` + `collect` reuses the allocation, and the result is
            // shrunk to its byte length.
            let mut narrow: Vec<u8> = codes
                .into_iter()
                .map(|code| u8::try_from(code).unwrap_or(u8::MAX))
                .collect();
            narrow.shrink_to_fit();
            Codes::Narrow(narrow)
        } else {
            Codes::Wide(codes)
        };
        Self {
            offsets,
            docs,
            chunk_offsets,
            chunks,
            codes,
            value_offsets,
            values,
        }
    }

    /// Where the postings counted in `parts` go: the features' offsets and their directories of
    /// chunks, and `docs` and `codes` cut into each chunk's places — one per feature of the
    /// chunk, in the order of [`ChunkCounts::features`].
    #[allow(clippy::type_complexity)]
    fn places<'p>(
        parts: &[ChunkCounts],
        doc_freqs: &[usize],
        mut docs: &'p mut [u16],
        mut codes: &'p mut [u16],
    ) -> (Vec<usize>, Vec<usize>, Vec<Chunk>, Vec<Vec<ChunkSlot<'p>>>) {
        let n_features = doc_freqs.len();
        let mut offsets = Vec::with_capacity(n_features + 1);
        offsets.push(0usize);
        let mut chunk_offsets = Vec::with_capacity(n_features + 1);
        chunk_offsets.push(0usize);
        let mut chunks = Vec::with_capacity(parts.iter().map(|part| part.features.len()).sum());
        let mut slots: Vec<Vec<ChunkSlot<'p>>> = parts
            .iter()
            .map(|part| Vec::with_capacity(part.features.len()))
            .collect();
        // The feature each chunk is at in its own.
        let mut cursors = vec![0usize; parts.len()];
        let mut total = 0usize;
        for (feature, &df) in doc_freqs.iter().enumerate() {
            let mut written = 0usize;
            let of_chunks = parts.iter().zip(&mut cursors).zip(&mut slots).enumerate();
            for (chunk, ((part, cursor), slots)) in of_chunks {
                if part.features.get(*cursor).map(|&id| id as usize) != Some(feature) {
                    continue;
                }
                let postings = part.counts[*cursor];
                *cursor += 1;
                chunks.push(Chunk {
                    id: u32::try_from(chunk).expect("corpus exceeds u32"),
                    start: u32::try_from(written).expect("corpus exceeds u32"),
                });
                let (chunk_docs, rest) = docs.split_at_mut(postings);
                docs = rest;
                let (chunk_codes, rest) = codes.split_at_mut(postings);
                codes = rest;
                slots.push((written, chunk_docs, chunk_codes));
                written += postings;
            }
            debug_assert_eq!(written, df);
            total += written;
            offsets.push(total);
            chunk_offsets.push(chunks.len());
        }
        (offsets, chunk_offsets, chunks, slots)
    }

    /// Writes the documents of one chunk (`rows`, in order) into its places `slots`, each with
    /// its count for a code, and returns the counts that do not fit one. `slot_of` is scratch,
    /// an entry per feature.
    fn fill(
        rows: &[vectorizer::CountRow],
        part: &ChunkCounts,
        mut slots: Vec<ChunkSlot<'_>>,
        slot_of: &mut [u32],
    ) -> Vec<LargeCount> {
        for (slot, &feature) in part.features.iter().enumerate() {
            // A chunk's features are no more than the features, which are `u32`.
            #[allow(clippy::cast_possible_truncation)]
            {
                slot_of[feature as usize] = slot as u32;
            }
        }
        let mut filled = vec![0usize; slots.len()];
        let mut large = Vec::new();
        for (low, row) in rows.iter().enumerate() {
            for (id, count) in vectorizer::counts(row) {
                let slot = slot_of[id as usize] as usize;
                let (start, docs, codes) = &mut slots[slot];
                let at = filled[slot];
                filled[slot] += 1;
                // Truncation intended: a chunk is at most 2^16 documents.
                #[allow(clippy::cast_possible_truncation)]
                {
                    docs[at] = low as u16;
                }
                codes[at] = u16::try_from(count).unwrap_or(u16::MAX);
                if count >= u32::from(u16::MAX) {
                    large.push(((id, *start + at), count));
                }
            }
        }
        large
    }

    /// [`Self::from_rows`] on one core, a posting at a time: the reference it is tested against.
    #[cfg(test)]
    fn from_rows_serial(
        rows: &[vectorizer::CountRow],
        doc_freqs: &[usize],
        weight: impl Fn(u32, u32) -> f64,
    ) -> Self {
        let n_features = doc_freqs.len();
        let mut offsets = Vec::with_capacity(n_features + 1);
        offsets.push(0usize);
        for &df in doc_freqs {
            offsets.push(offsets.last().copied().unwrap_or(0) + df);
        }
        let total = offsets[n_features];
        let mut docs = vec![0u16; total];
        let mut directories: Vec<Vec<Chunk>> = vec![Vec::new(); n_features];
        let mut codes = vec![0u16; total];
        let mut max_code = 0u16;
        let mut cursor: Vec<usize> = offsets[..n_features].to_vec();
        let mut tables: Vec<Vec<f64>> = vec![Vec::new(); n_features];
        for (doc, row) in rows.iter().enumerate() {
            let doc = u32::try_from(doc).expect("corpus exceeds u32");
            for (id, count) in vectorizer::counts(row) {
                let feature = id as usize;
                let w = weight(id, count);
                let table = &mut tables[feature];
                // Distinct by bit pattern, so every weight is reproduced exactly.
                let code = table
                    .iter()
                    .position(|v| v.to_bits() == w.to_bits())
                    .unwrap_or_else(|| {
                        table.push(w);
                        table.len() - 1
                    });
                let at = cursor[feature];
                // Truncation intended: the low bits; the high ones go to the directory.
                #[allow(clippy::cast_possible_truncation)]
                {
                    docs[at] = doc as u16;
                }
                let chunk = doc >> CHUNK_BITS;
                let directory = &mut directories[feature];
                if directory.last().is_none_or(|last| last.id != chunk) {
                    directory.push(Chunk {
                        id: chunk,
                        start: u32::try_from(at - offsets[feature]).expect("corpus exceeds u32"),
                    });
                }
                let code =
                    u16::try_from(code).expect("an n-gram with over 65,536 distinct weights");
                codes[at] = code;
                max_code = max_code.max(code);
                cursor[feature] += 1;
            }
        }
        let mut value_offsets = Vec::with_capacity(n_features + 1);
        value_offsets.push(0usize);
        let mut values = Vec::with_capacity(tables.iter().map(Vec::len).sum());
        for table in tables {
            values.extend(table);
            value_offsets.push(values.len());
        }
        let codes = if u8::try_from(max_code).is_ok() {
            // Narrowed in place: `into_iter` + `collect` reuses the allocation, and the result is
            // shrunk to its byte length.
            let mut narrow: Vec<u8> = codes
                .into_iter()
                .map(|code| u8::try_from(code).unwrap_or(u8::MAX))
                .collect();
            narrow.shrink_to_fit();
            Codes::Narrow(narrow)
        } else {
            Codes::Wide(codes)
        };
        let mut chunk_offsets = Vec::with_capacity(n_features + 1);
        chunk_offsets.push(0usize);
        let mut chunks = Vec::with_capacity(directories.iter().map(Vec::len).sum());
        for directory in directories {
            chunks.extend(directory);
            chunk_offsets.push(chunks.len());
        }
        Self {
            offsets,
            docs,
            chunk_offsets,
            chunks,
            codes,
            value_offsets,
            values,
        }
    }

    fn get(&self, feature: usize) -> Option<PostingList<'_>> {
        // A feature's two offsets are taken as one range of each array: one bounds check, not
        // one per offset. No feature of the vocabulary is past the offsets; one that is has no
        // postings.
        let pair = feature..feature.checked_add(2)?;
        let &[start, end] = self.offsets.get(pair.clone())? else {
            return None;
        };
        let (&[vstart, vend], &[cstart, cend]) =
            (&self.value_offsets[pair.clone()], &self.chunk_offsets[pair])
        else {
            return None;
        };
        Some(PostingList {
            docs: &self.docs[start..end],
            chunks: &self.chunks[cstart..cend],
            codes: match &self.codes {
                Codes::Narrow(codes) => CodeSlice::Narrow(&codes[start..end]),
                Codes::Wide(codes) => CodeSlice::Wide(&codes[start..end]),
            },
            values: &self.values[vstart..vend],
        })
    }
}

/// Documents per cell of the [`Cells`], as a shift: 32.
const CELL_BITS: u32 = 5;

/// The cells of a block of the blocked scorer.
const CELLS_PER_BLOCK: usize = (BLOCK >> CELL_BITS) as usize;

/// The cell bounds are kept where a feature's cells are no more than this share of its postings,
/// over the corpus: there the documents next to each other are alike (a sorted corpus of names),
/// a cell's bound is near what its documents score, and reading the cells costs a third of
/// reading the postings. In a corpus in no order nearly every posting is a cell of its own.
const CELLS_MAX_SHARE: f64 = 0.4;

/// Per feature, the cells — runs of 32 documents — it has postings in, each with the number of
/// its postings there and the most one of them can add to a document's similarity: the greatest
/// `weight / document norm` among them.
///
/// A document's similarity to a query is the sum over the query's features of
/// `query weight / query norm * weight / document norm`; so the sum of
/// `query weight / query norm * a cell's greatest` over the features is a bound on the
/// similarity of every document of the cell. Where the bound is below what a document needs to
/// be among the best `top_k` found so far, the cell's postings are not read at all.
#[derive(Debug, Clone)]
struct Cells {
    /// `keys[offsets[f]..offsets[f + 1]]` (and the same range of `greatest`) are feature `f`'s
    /// cells, in the order of its postings.
    offsets: Vec<usize>,
    /// For each chunk of [`Postings::chunks`]: where its cells begin in `keys`.
    chunk_starts: Vec<u32>,
    /// A cell's place in its chunk (`document's low bits >> CELL_BITS`) in the high bits, and
    /// the number of the feature's postings in it, less one, in the low `CELL_BITS`.
    keys: Vec<u16>,
    /// Rounded up, so that the bound is one.
    greatest: Vec<f32>,
}

impl Cells {
    /// The cells of a matcher's postings, where its searches use them: a corpus the blocked
    /// scorer searches (see `TFIDFMatcher::top_k_matches`), and one they pay for.
    fn of(
        postings: &Postings,
        norms: &[f64],
        n_docs: usize,
        positive_weights: bool,
    ) -> Option<Self> {
        (n_docs > SCAN_MAX_DOCS && positive_weights)
            .then(|| Self::build(postings, norms))
            .flatten()
    }

    /// The cells of `postings` over documents of the norms `norms`; `None` where they are too
    /// many to pay (see [`CELLS_MAX_SHARE`]).
    fn build(postings: &Postings, norms: &[f64]) -> Option<Self> {
        Self::build_within(postings, norms, CELLS_MAX_SHARE)
    }

    /// [`Self::build`], for cells up to the share `max_share` of the postings.
    fn build_within(postings: &Postings, norms: &[f64], max_share: f64) -> Option<Self> {
        let n_features = postings.offsets.len().checked_sub(1)?;
        let mut offsets = Vec::with_capacity(n_features + 1);
        offsets.push(0usize);
        let mut chunk_starts = Vec::with_capacity(postings.chunks.len());
        // The cells are counted first, which reads only the documents' low bits: where they do
        // not pay, they are not built.
        let mut n_cells = 0usize;
        for feature in 0..n_features {
            let list = postings.get(feature)?;
            for index in 0..list.chunks.len() {
                let docs = &list.docs[list.chunk_range(index)];
                n_cells += usize::from(!docs.is_empty())
                    + docs
                        .windows(2)
                        .filter(|pair| pair[0] >> CELL_BITS != pair[1] >> CELL_BITS)
                        .count();
            }
        }
        #[allow(clippy::cast_precision_loss)]
        if n_cells as f64 > max_share * postings.docs.len() as f64 {
            return None;
        }
        let mut keys: Vec<u16> = Vec::with_capacity(n_cells);
        let mut greatest: Vec<f32> = Vec::with_capacity(n_cells);
        for feature in 0..n_features {
            let list = postings.get(feature)?;
            for index in 0..list.chunks.len() {
                chunk_starts.push(u32::try_from(keys.len()).ok()?);
                let base = list.chunks[index].id << CHUNK_BITS;
                // The cell being gathered: its place, its postings less one, its greatest.
                let mut cell: Option<(u16, u16, f64)> = None;
                let mut close = |cell: Option<(u16, u16, f64)>| {
                    if let Some((place, more, most)) = cell {
                        keys.push((place << CELL_BITS) | more);
                        // Truncation intended: the nearest `f32`, then the next one up if that
                        // is below.
                        #[allow(clippy::cast_possible_truncation)]
                        let mut rounded = most as f32;
                        if f64::from(rounded) < most {
                            rounded = f32::from_bits(rounded.to_bits() + 1);
                        }
                        greatest.push(rounded);
                    }
                };
                for pos in list.chunk_range(index) {
                    let low = list.docs[pos];
                    let place = low >> CELL_BITS;
                    let norm = norms[(base | u32::from(low)) as usize];
                    let adds = if norm > 0.0 {
                        list.values[list.codes.get(pos)] / norm
                    } else {
                        0.0
                    };
                    match &mut cell {
                        Some((held, more, most)) if *held == place => {
                            *more += 1;
                            *most = most.max(adds);
                        }
                        _ => {
                            close(cell.take());
                            cell = Some((place, 0, adds));
                        }
                    }
                }
                close(cell);
            }
            offsets.push(keys.len());
        }
        debug_assert_eq!(keys.len(), n_cells);
        Some(Self {
            offsets,
            chunk_starts,
            keys,
            greatest,
        })
    }
}

/// Documents per block of the blocked scorer: its block-local score array is 64 KiB. On an Apple
/// M5 Pro and an AMD EPYC 9554 (Zen 4) alike, 2^13 and 2^14 are the fastest, within the noise of
/// each other; at a million documents 2^12 is 1–6% slower and 2^11 3–10%. Zen 4 is as fast with
/// the array twice its 32 KiB L1: the array is gone over in order once per block, and the
/// scattered adds into it are few per line.
///
/// The build environment variable `TFIDF_BLOCK_BITS` sets it as a power of two, from 5 (one cell)
/// to 16 (a chunk), for a machine where another size is faster; `benches/block_sizes.sh`
/// measures them.
const BLOCK: u32 = 1 << BLOCK_BITS;

/// See [`BLOCK`].
const BLOCK_BITS: u32 = match option_env!("TFIDF_BLOCK_BITS") {
    Some(bits) => parse_block_bits(bits),
    None => 13,
};

/// `TFIDF_BLOCK_BITS` as a number, checked at compile time.
const fn parse_block_bits(bits: &str) -> u32 {
    let bytes = bits.as_bytes();
    assert!(!bytes.is_empty(), "TFIDF_BLOCK_BITS is empty");
    let mut value = 0u32;
    let mut at = 0;
    while at < bytes.len() {
        assert!(
            bytes[at].is_ascii_digit(),
            "TFIDF_BLOCK_BITS is not a number"
        );
        value = value * 10 + (bytes[at] - b'0') as u32;
        at += 1;
    }
    assert!(
        value >= CELL_BITS && value <= CHUNK_BITS,
        "TFIDF_BLOCK_BITS must be from 5 to 16"
    );
    value
}

/// A block-local index masked with this is the same index — it is below [`BLOCK`] — and the
/// compiler sees it is within a block's arrays, which it then indexes with no bounds check.
const BLOCK_MASK: usize = BLOCK as usize - 1;

/// The block-local running scores of the blocked scorer.
type BlockScores = [f64; BLOCK as usize];

/// Per cell of a block: its bound, or whether it is read.
type PerCell<T> = [T; CELLS_PER_BLOCK];

/// One query feature's pass over one block of the blocked scorer. A block lies within one chunk
/// of the posting lists, and its bounds are relative to that chunk, like the stored documents.
#[derive(Clone, Copy)]
struct BlockRange {
    start: u32,
    end: u32,
}

impl BlockRange {
    /// Adds the `weights` of the block's documents to the block-local `scores`: `docs` is a
    /// list up to the end of the block's chunk, of which those from `pos` on are in the block or
    /// past it. Returns the position of the first document past the block.
    #[inline]
    fn add(self, docs: &[u16], pos: usize, scores: &mut BlockScores, weights: Weights) -> usize {
        let rest = &docs[pos..];
        let mut added = 0usize;
        // One loop per kind of weights; each ends at the list's end or at the first document
        // past the block, which is the one test per posting.
        match weights {
            Weights::One(product) => {
                for &doc in rest {
                    if u32::from(doc) >= self.end {
                        break;
                    }
                    scores[usize::from(doc) & BLOCK_MASK] += product;
                    added += 1;
                }
            }
            Weights::Narrow(products, codes) => {
                let (products, mask) = masked(products);
                for (&doc, &code) in rest.iter().zip(&codes[pos..docs.len()]) {
                    if u32::from(doc) >= self.end {
                        break;
                    }
                    scores[usize::from(doc) & BLOCK_MASK] += products[usize::from(code) & mask];
                    added += 1;
                }
            }
            Weights::Wide(products, codes) => {
                let (products, mask) = masked(products);
                for (&doc, &code) in rest.iter().zip(&codes[pos..docs.len()]) {
                    if u32::from(doc) >= self.end {
                        break;
                    }
                    scores[usize::from(doc) & BLOCK_MASK] += products[usize::from(code) & mask];
                    added += 1;
                }
            }
        }
        pos + added
    }
}

/// The weights of a feature's postings, as the products a query adds for them (see
/// [`PostingList::products`]): one for all, or one per code, in codes of either width, so that
/// the width is not tested per posting.
#[derive(Clone, Copy)]
enum Weights<'a> {
    One(f64),
    Narrow(&'a [f64], &'a [u8]),
    Wide(&'a [f64], &'a [u16]),
}

impl Weights<'_> {
    /// Adds the weights of the postings `range` of a list, all of one block, to the block-local
    /// scores of their documents `docs[range]`.
    ///
    /// A block begins at a multiple of its size within its chunk, so a document's place in it
    /// is its low bits; the mask also tells the compiler it is within the scores, which it then
    /// indexes with no bounds check. The products are masked ([`masked`]) here, next to the
    /// loop, where the compiler sees the mask is of their length.
    #[inline]
    fn add(self, docs: &[u16], range: std::ops::Range<usize>, scores: &mut BlockScores) {
        let docs = &docs[range.clone()];
        match self {
            Weights::One(product) => {
                for &doc in docs {
                    scores[usize::from(doc) & BLOCK_MASK] += product;
                }
            }
            Weights::Narrow(products, codes) => {
                let (products, mask) = masked(products);
                for (&doc, &code) in docs.iter().zip(&codes[range]) {
                    scores[usize::from(doc) & BLOCK_MASK] += products[usize::from(code) & mask];
                }
            }
            Weights::Wide(products, codes) => {
                let (products, mask) = masked(products);
                for (&doc, &code) in docs.iter().zip(&codes[range]) {
                    scores[usize::from(doc) & BLOCK_MASK] += products[usize::from(code) & mask];
                }
            }
        }
    }
}

/// A feature's cells in one block, and which of the block's cells are to be read.
#[derive(Clone, Copy)]
struct LiveCells<'a> {
    /// The feature's cells in the block (see [`Cells::keys`]).
    keys: &'a [u16],
    /// The place in its chunk of the block's first cell.
    first: u16,
    /// Per cell of the block: whether a document of it can be among the best.
    live: &'a PerCell<bool>,
}

impl LiveCells<'_> {
    /// [`Weights::add`] over the postings of the live cells alone: `docs` from `pos` on are the
    /// feature's postings in the block, cell after cell.
    #[inline]
    fn accumulate(self, docs: &[u16], mut pos: usize, scores: &mut BlockScores, weights: Weights) {
        for &key in self.keys {
            let postings = usize::from(key & ((1 << CELL_BITS) - 1)) + 1;
            // A cell of the block is one of its `CELLS_PER_BLOCK`: the mask changes nothing.
            if self.live[usize::from((key >> CELL_BITS) - self.first) & (CELLS_PER_BLOCK - 1)] {
                weights.add(docs, pos..pos + postings, &mut *scores);
            }
            pos += postings;
        }
    }
}

/// Corpora up to this many documents (a 256 KiB score array) are scored by the plain scan. On a
/// corpus of names the two scorers take the same time at about 28,000 documents; at 100,000 the
/// blocked one takes half the scan's.
const SCAN_MAX_DOCS: usize = 1 << 15;

/// One feature of a query, for the blocked scorer.
struct QueryFeature<'a> {
    list: PostingList<'a>,
    /// See [`PostingList::products`].
    products: Vec<f64>,
    /// What the feature adds to a similarity per unit of a posting's `weight / document norm`:
    /// the query's weight for it over the query's norm.
    per_unit: f64,
    /// Where the feature's chunks begin in [`Postings::chunks`] (and [`Cells::chunk_starts`]).
    chunk_base: usize,
    /// The feature's cells in [`Cells::keys`]; empty without cell bounds.
    cells: std::ops::Range<usize>,
}

impl QueryFeature<'_> {
    /// Adds the feature's postings in a block to the block's scores: `docs` are its documents
    /// up to the end of the block's chunk, `pos` the first of the block. With `by_cells` —
    /// the feature's cells in the block, the number of its postings there, and whether none
    /// of the block's cells is read — only the postings of the cells that are read. Returns
    /// the position of the first posting past the block.
    #[inline]
    fn accumulate(
        &self,
        docs: &[u16],
        pos: usize,
        block: BlockRange,
        scores: &mut BlockScores,
        by_cells: Option<(LiveCells<'_>, usize, bool)>,
    ) -> usize {
        // Most n-grams occur once per document, so a single weight is the usual case.
        let weights = match (self.products.as_slice(), self.list.codes) {
            (&[product], _) => Weights::One(product),
            (products, CodeSlice::Narrow(codes)) => Weights::Narrow(products, codes),
            (products, CodeSlice::Wide(codes)) => Weights::Wide(products, codes),
        };
        match by_cells {
            Some((_, postings, true)) => pos + postings,
            Some((cells, postings, false)) => {
                cells.accumulate(docs, pos, scores, weights);
                pos + postings
            }
            None => block.add(docs, pos, scores, weights),
        }
    }
}

impl Cells {
    /// The bounds of the cells of one block — of the chunk `chunk`, its first cell at the place
    /// `first_cell` there — into `cell_bounds`: for each feature, its cells in the block are
    /// read from where it stands (`cell_cursors`), and their range and the number of its
    /// postings in them noted in `spans`.
    fn bound_block(
        &self,
        features: &[QueryFeature<'_>],
        cursors: &[(usize, usize)],
        (cell_cursors, spans): (&mut [usize], &mut [(usize, usize, usize)]),
        cell_bounds: &mut PerCell<f64>,
        (chunk, first_cell): (u32, u16),
    ) {
        cell_bounds.fill(0.0);
        let first_cell = usize::from(first_cell);
        let end_cell = first_cell + CELLS_PER_BLOCK;
        for ((feature, cursor), (at, span)) in features
            .iter()
            .zip(cursors)
            .zip(cell_cursors.iter_mut().zip(spans.iter_mut()))
        {
            let (_, chunk_index) = *cursor;
            *span = (*at, *at, 0);
            let chunks = feature.list.chunks;
            if chunks.get(chunk_index).is_none_or(|c| c.id != chunk) {
                continue;
            }
            // The feature's cells in this chunk end where the next chunk's begin.
            let chunk_end = if chunk_index + 1 < chunks.len() {
                self.chunk_starts[feature.chunk_base + chunk_index + 1] as usize
            } else {
                feature.cells.end
            };
            let mut postings = 0usize;
            let cells = self.keys[*at..chunk_end]
                .iter()
                .zip(&self.greatest[*at..chunk_end]);
            for (&key, &greatest) in cells {
                let place = usize::from(key >> CELL_BITS);
                if place >= end_cell {
                    break;
                }
                // A cell of the block: the mask changes nothing.
                cell_bounds[(place - first_cell) & (CELLS_PER_BLOCK - 1)] +=
                    feature.per_unit * f64::from(greatest);
                postings += usize::from(key & ((1 << CELL_BITS) - 1)) + 1;
                *at += 1;
            }
            span.1 = *at;
            span.2 = postings;
        }
    }
}

/// Per-thread scratch for the blocked scorer (see `TFIDFMatcher::top_k_matches`).
struct BlockScratch {
    /// Block-local running scores, all 0.0 between searches.
    scores: Box<BlockScores>,
    /// Per query feature: the position reached in its posting list, and the chunk it is in.
    cursors: Vec<(usize, usize)>,
    /// With the cell bounds — per query feature: the cell reached in its cells, and its cells
    /// and postings in the block at hand.
    cell_cursors: Vec<usize>,
    spans: Vec<(usize, usize, usize)>,
    /// Per cell of the block at hand: the bound on its documents' similarity, and whether it
    /// is read.
    cell_bounds: Box<PerCell<f64>>,
    live: Box<PerCell<bool>>,
}

impl Default for BlockScratch {
    fn default() -> Self {
        Self {
            scores: boxed_array(0.0),
            cursors: Vec::new(),
            cell_cursors: Vec::new(),
            spans: Vec::new(),
            cell_bounds: boxed_array(0.0),
            live: boxed_array(true),
        }
    }
}

/// An array of `N` copies of `value`, made on the heap: the arrays of a block of 2^16 documents
/// are half a megabyte, too much to pass through the stack.
fn boxed_array<T: Clone, const N: usize>(value: T) -> Box<[T; N]> {
    vec![value; N]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("a vec of N elements"))
}

impl BlockScratch {
    /// Ready for a query of the `features`.
    fn prepare(&mut self, features: &[QueryFeature<'_>]) {
        self.cursors.clear();
        self.cursors.resize(features.len(), (0, 0));
        self.cell_cursors.clear();
        self.cell_cursors
            .extend(features.iter().map(|feature| feature.cells.start));
        self.spans.clear();
        self.spans.resize(features.len(), (0, 0, 0));
        self.live.fill(true);
    }
}

/// Marks the cells of a block that are read: those whose bound is not below `floor`. Returns
/// whether all are, and whether none with a posting is.
fn mark_live(live: &mut PerCell<bool>, cell_bounds: &PerCell<f64>, floor: f64) -> (bool, bool) {
    let (mut all, mut none) = (true, true);
    for (live, &bound) in live.iter_mut().zip(cell_bounds) {
        *live = bound * (1.0 + 1e-6) + 1e-9 >= floor;
        all &= *live;
        none &= !*live || bound == 0.0;
    }
    (all, none)
}

/// How many matches a search returns.
#[derive(Debug, Clone, Copy)]
struct Limit {
    top_k: usize,
    /// With every document as similar as the last of the `top_k`, up to this many in all.
    with_ties: Option<usize>,
}

impl Limit {
    /// The best `top_k`.
    fn top(top_k: usize) -> Self {
        Self {
            top_k,
            with_ties: None,
        }
    }
}

/// The best `top_k` documents of those offered, whatever the order they are offered in: by
/// similarity, and of two of the same similarity the one of the lower index. Asked for with the
/// ties (see [`Limit`]), the documents as similar as the last of them are kept too.
struct Top {
    /// The worst of the kept on top.
    heap: BinaryHeap<Scored>,
    limit: Limit,
    /// With the ties: the documents of the worst kept one's similarity that the `top_k` have
    /// no room for.
    ties: Vec<Scored>,
}

impl Top {
    fn new(limit: Limit) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(limit.top_k + 1),
            limit,
            ties: Vec::new(),
        }
    }

    /// Whether the `top_k` best changed (and with them, perhaps, the floor).
    // (Two documents are of one similarity when it is the same number: the same n-grams give
    // the same sum, and nothing nearer than that is meant.)
    #[allow(clippy::float_cmp)]
    #[inline]
    fn offer(&mut self, sim: f64, idx: usize) -> bool {
        let offered = Scored { sim, idx };
        if self.heap.len() < self.limit.top_k {
            self.heap.push(offered);
            return true;
        }
        // The worst kept is replaced where it is — one sift down the heap, not the two of
        // taking it out and putting the other in.
        let Some(mut place) = self.heap.peek_mut() else {
            return false;
        };
        let worst = *place;
        if self.limit.with_ties.is_none() {
            if offered < worst {
                *place = offered;
                return true;
            }
            return false;
        }
        if sim > worst.sim {
            *place = offered;
            drop(place);
            // The one it took the place of is still as similar as the last of the best, or
            // the last is now a more similar one and nothing kept beside them is its like.
            if self.heap.peek().is_some_and(|last| last.sim == worst.sim) {
                self.ties.push(worst);
            } else {
                self.ties.clear();
            }
            true
        } else {
            if sim == worst.sim {
                self.ties.push(offered);
            }
            false
        }
    }

    /// The similarity below which no document can be taken in any more; negative infinity
    /// while fewer than `top_k` are held.
    fn floor(&self) -> f64 {
        match self.heap.peek() {
            Some(worst) if self.heap.len() == self.limit.top_k => worst.sim,
            _ => f64::NEG_INFINITY,
        }
    }

    /// The kept, best first.
    fn into_sorted(self) -> Vec<Scored> {
        let Some(at_most) = self.limit.with_ties else {
            return self.heap.into_sorted_vec();
        };
        let mut kept = self.heap.into_vec();
        kept.extend(self.ties);
        kept.sort_unstable();
        kept.truncate(at_most.max(self.limit.top_k));
        kept
    }
}

thread_local! {
    static SCRATCH: RefCell<ScoreScratch> = RefCell::new(ScoreScratch::default());
    static BLOCK_SCRATCH: RefCell<BlockScratch> = RefCell::new(BlockScratch::default());
}

/// The cosine similarity of a document of norm `norm` with dot product `score` against a query
/// of norm `q_norm`.
#[inline]
fn similarity(score: f64, q_norm: f64, norm: f64) -> f64 {
    let denom = q_norm * norm;
    if denom == 0.0 { 0.0 } else { score / denom }
}

/// Each of the (non-negative) `norms` as the greatest `f32` not above it.
fn lowered(norms: &[f64]) -> Vec<f32> {
    norms
        .iter()
        .map(|&norm| {
            // Rounded to the nearest, and then down if that is above.
            #[allow(clippy::cast_possible_truncation)]
            let low = norm as f32;
            if f64::from(low) > norm {
                f32::from_bits(low.to_bits() - 1)
            } else {
                low
            }
        })
        .collect()
}

/// Rounds a similarity score to 2 decimal places.
#[inline]
fn round_confidence(sim: f64) -> f64 {
    (sim * 100.0).round() / 100.0
}

#[derive(Debug, Copy, Clone, PartialEq)]
struct Scored {
    sim: f64,
    idx: usize,
}

impl Eq for Scored {}

impl Ord for Scored {
    /// The better is the lesser: of the higher similarity, or of the same and the lower index.
    /// So a max-heap has its worst on top, and an ascending sort puts the best first.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .sim
            .partial_cmp(&self.sim)
            .unwrap_or(Equal)
            .then_with(|| self.idx.cmp(&other.idx))
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl TFIDFMatcher {
    /// The n-grams of `text`, separated by spaces, split [within words](Splitting::WithinWords).
    #[cfg(test)]
    fn text_into_ngrams(text: &str, n: usize) -> String {
        Self::split_into_ngrams(text, n, Splitting::WithinWords)
    }

    /// The n-grams of `text`, separated by spaces (with a space within an n-gram as `␣`).
    #[cfg(test)]
    fn split_into_ngrams(text: &str, n: usize, splitting: Splitting) -> String {
        Splitter { n, splitting }.ngram_string(text)
    }

    /// The normalized characters of `text` (see [`split::normalized`]).
    #[cfg(test)]
    fn normalize(text: &str) -> String {
        split::normalized(text).collect()
    }

    /// The corpus, shareable with another matcher via [`Self::from_shared`]. A match's
    /// [`MatchEntry::haystack_idx`] indexes it.
    #[must_use]
    pub fn shared_haystack(&self) -> &Arc<[Box<str>]> {
        &self.haystack
    }

    /// Drops the corpus strings, for a caller that identifies matches by
    /// [`MatchEntry::haystack_idx`] alone: the matcher needs them only to fill
    /// [`MatchEntry::haystack`], which is empty from then on. A corpus shared with other matchers
    /// is freed once each of them has discarded it.
    pub fn discard_haystack(&mut self) {
        self.haystack = Arc::from(Vec::new());
    }

    /// Creates a new TF-IDF matcher from a corpus of strings.
    ///
    /// # Arguments
    /// * `haystack` - The corpus of strings to match against.
    /// * `ngram_length` - The length of n-grams to use (e.g., 3 for trigrams).
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    ///
    /// # Panics
    /// Panics if the corpus contains more than `u32::MAX` documents (the inverted index stores
    /// document indices as `u32`).
    pub fn new<T>(
        haystack: impl IntoIterator<Item = T>,
        ngram_length: usize,
    ) -> Result<Self, MatcherError>
    where
        T: Into<String>,
    {
        let haystack: Arc<[Box<str>]> = haystack
            .into_iter()
            .map(|s| s.into().into_boxed_str())
            .collect();
        Self::from_shared(haystack, ngram_length)
    }

    /// Creates a new TF-IDF matcher over a corpus shared with other matchers — typically
    /// [`Self::shared_haystack`] of a matcher with another n-gram length — without copying it.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    ///
    /// # Panics
    /// Panics if the corpus contains more than `u32::MAX` documents (the inverted index stores
    /// document indices as `u32`).
    #[must_use = "building a matcher is costly"]
    pub fn from_shared(
        haystack: Arc<[Box<str>]>,
        ngram_length: usize,
    ) -> Result<Self, MatcherError> {
        Self::builder(ngram_length).build_shared(haystack)
    }

    /// A [`Builder`] of matchers of n-grams of `ngram_length`, for the choices [`Self::new`]
    /// makes by default: how the text is split, how queries are weighted, and whether the corpus
    /// strings are kept.
    ///
    /// ```
    /// use tf_idf_matcher::{Splitting, TFIDFMatcher};
    ///
    /// let matcher = TFIDFMatcher::builder(3)
    ///     .splitting(Splitting::AcrossWords)
    ///     .keep_haystack(false)
    ///     .build(["Ivanov Petr", "Petr Ivanov"])?;
    /// let found = matcher.find("IVANOV, Petr", 1)?;
    /// assert_eq!(found.matches[0].haystack_idx, 0);
    /// assert_eq!(found.matches[0].haystack, ""); // not kept
    /// # Ok::<(), tf_idf_matcher::MatcherError>(())
    /// ```
    pub fn builder(ngram_length: usize) -> Builder {
        Builder {
            ngram_length,
            splitting: Splitting::default(),
            query_weighting: QueryWeighting::default(),
            keep_haystack: true,
        }
    }

    /// The matcher of the counts `fitting` learned from the documents of `haystack` (or from as
    /// many documents, where the strings are not kept).
    fn from_fitting(
        haystack: Arc<[Box<str>]>,
        fitting: vectorizer::Fitting<'_, Splitter>,
        builder: &Builder,
    ) -> Self {
        use rayon::prelude::*;
        let (fitted, rows, doc_freqs) = fitting.finish();
        let n_docs = rows.len();
        // A posting's weight is its count times the feature's idf — the value `transform` stores —
        // so the norms and postings are built straight from the counts, with no matrix between.
        let idf: Vec<f64> = doc_freqs
            .iter()
            .map(|&df| Vectorizer::idf(n_docs, df))
            .collect();
        let weight = |id: u32, count: u32| f64::from(count) * idf[id as usize];
        let haystack_norm: Vec<f64> = rows
            .par_iter()
            .map(|row| {
                vectorizer::counts(row)
                    .map(|(id, count)| {
                        let x = weight(id, count);
                        x * x
                    })
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        // A weight is a count, of 1 or more, times its feature's idf: all are positive where
        // the idf of every feature that occurs is.
        let positive_weights = idf
            .iter()
            .zip(&doc_freqs)
            .all(|(&idf, &df)| df == 0 || idf > 0.0);
        let postings = Postings::from_rows(rows, &doc_freqs, weight);
        let cells = Cells::of(&postings, &haystack_norm, n_docs, positive_weights);
        Self {
            haystack,
            fitted,
            postings,
            low_norms: lowered(&haystack_norm),
            haystack_norm,
            n_docs,
            ngram_length: builder.ngram_length,
            positive_weights,
            query_weighting: builder.query_weighting,
            splitting: builder.splitting,
            cells,
        }
    }

    /// The matcher with the n-grams of its queries weighted as `weighting` says; the default is
    /// [`QueryWeighting::CorpusIdf`]. The index is the same for either, so this costs nothing and
    /// can be changed at any time (see [`Self::set_query_weighting`]); it is saved with the
    /// matcher.
    #[must_use]
    pub fn with_query_weighting(mut self, weighting: QueryWeighting) -> Self {
        self.query_weighting = weighting;
        self
    }

    /// Sets how the n-grams of a query are weighted (see [`Self::with_query_weighting`]).
    pub fn set_query_weighting(&mut self, weighting: QueryWeighting) {
        self.query_weighting = weighting;
    }

    /// How the n-grams of a query are weighted.
    #[must_use]
    pub fn query_weighting(&self) -> QueryWeighting {
        self.query_weighting
    }

    /// How the corpus and the queries are split into n-grams (see
    /// [`Builder::splitting`]).
    #[must_use]
    pub fn splitting(&self) -> Splitting {
        self.splitting
    }

    /// How the corpus was split into n-grams, and a needle is.
    fn splitter(&self) -> Splitter {
        Splitter {
            n: self.ngram_length,
            splitting: self.splitting,
        }
    }

    /// The features of `needle` the corpus has, ascending, with their counts.
    fn needle_feature_counts(&self, needle: &str) -> Vec<(usize, u32)> {
        let splitter = self.splitter();
        let mut prepared = String::new();
        splitter.prepare(needle, &mut prepared);
        self.fitted.feature_counts(splitter.ngrams(&prepared))
    }

    /// A needle's vector and its norm. With [`QueryWeighting::CorpusIdf`] each of its n-grams the
    /// corpus has is weighted as in a document — its count times the corpus's idf, made the same
    /// way from the feature's document frequency (the length of its posting list) — so a needle
    /// equal to a document has that document's vector, and a similarity of 1 to it. With
    /// [`QueryWeighting::Count`] the weight is the count. N-grams the corpus does not have are
    /// left out.
    fn query_vector(&self, needle: &str) -> (CsVec<f64>, f64) {
        let (indices, values): (Vec<usize>, Vec<f64>) = self
            .needle_feature_counts(needle)
            .into_iter()
            .map(|(feature, count)| {
                let weight = match self.query_weighting {
                    QueryWeighting::CorpusIdf => {
                        let df =
                            self.postings.offsets[feature + 1] - self.postings.offsets[feature];
                        f64::from(count) * Vectorizer::idf(self.n_docs, df)
                    }
                    QueryWeighting::Count => f64::from(count),
                };
                (feature, weight)
            })
            .unzip();
        // Summed in ascending feature order, as a document's norm is.
        let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
        (CsVec::new(self.fitted.n_features(), indices, values), norm)
    }

    /// Score a query's sparse TF-IDF vector against the corpus via the inverted index and return the
    /// top-`top_k` `(document, cosine similarity)` matches, highest first; of two documents of
    /// the same similarity, the one of the lower index first. Only documents sharing a feature
    /// with the query are visited. Same result as [`Self::top_k_matches_scan`], computed in
    /// cache-sized blocks of documents.
    ///
    /// The scan accumulates each query feature's postings into a corpus-wide score array — a
    /// cache miss per posting on a large corpus. Here each block of documents is scored over
    /// all the features (in the same feature order, so every score is the same floating-point
    /// sum) in a block-local array, and its documents offered to the selection at once. So the
    /// selection's floor is known while the later blocks are scored: a document whose score
    /// cannot reach it is passed over without the division a similarity takes, and a cell of
    /// documents none of which can (see [`Cells`]) is not read at all.
    fn top_k_matches(
        &self,
        needle_v: CsVecView<f64>,
        q_norm: f64,
        limit: Limit,
    ) -> Vec<MatchEntry<'_>> {
        if limit.top_k == 0 || q_norm == 0.0 {
            return Vec::new();
        }
        // The cell bounds hold for positive weights alone; corpora and queries with a zero or
        // negative weight are left to the scan.
        // A small corpus's score array fits in cache, where the plain scan is cheaper.
        if self.n_docs <= SCAN_MAX_DOCS
            || !self.positive_weights
            || needle_v.iter().any(|(_, &q)| q <= 0.0)
        {
            return self.top_k_matches_scan(needle_v, q_norm, limit);
        }
        self.top_k_matches_blocked(needle_v, q_norm, limit)
    }

    /// [`Self::top_k_matches`] for a corpus and a query of positive weights.
    fn top_k_matches_blocked(
        &self,
        needle_v: CsVecView<f64>,
        q_norm: f64,
        limit: Limit,
    ) -> Vec<MatchEntry<'_>> {
        let cells = self.cells.as_ref();
        let features = self.query_features(needle_v, q_norm, cells);
        let mut top = Top::new(limit);
        BLOCK_SCRATCH.with(|cell| {
            let scratch = &mut *cell.borrow_mut();
            scratch.prepare(&features);
            let BlockScratch {
                scores,
                cursors,
                cell_cursors,
                spans,
                cell_bounds,
                live,
            } = scratch;
            // The selection's floor as a dot product per unit of document norm (see
            // `offer_past_floor`).
            let mut floor_dot = f64::NEG_INFINITY;

            // Document ids are `u32` (checked at construction), so the block bounds are too.
            let n_docs = u32::try_from(self.n_docs).expect("corpus exceeds u32");
            let mut block_start = 0u32;
            while block_start < n_docs {
                let block_end = block_start.saturating_add(BLOCK).min(n_docs);
                let mut any = false;
                // A block is within one chunk (`BLOCK` divides the chunk size).
                let chunk = block_start >> CHUNK_BITS;
                let base = chunk << CHUNK_BITS;
                let block = BlockRange {
                    start: block_start - base,
                    end: block_end - base,
                };
                // The cells of the block that are read: all of them, unless the cell bounds
                // tell that the documents of some are below the floor.
                // Truncation intended: a cell's place in its chunk is 11 bits.
                #[allow(clippy::cast_possible_truncation)]
                let first_cell = (block.start >> CELL_BITS) as u16;
                let mut all_live = true;
                let mut none_live = false;
                if let Some(cells) = cells {
                    cells.bound_block(
                        &features,
                        cursors,
                        (cell_cursors, spans),
                        cell_bounds,
                        (chunk, first_cell),
                    );
                    // A document below the floor is in no selection, whichever documents are
                    // read after it; so a cell whose bound is below the floor — by a margin:
                    // the bound is a sum made in another order than a similarity — is not read.
                    let floor = top.floor();
                    if floor > f64::NEG_INFINITY {
                        (all_live, none_live) = mark_live(live, cell_bounds, floor);
                    }
                }
                for ((feature, cursor), span) in
                    features.iter().zip(cursors.iter_mut()).zip(spans.iter())
                {
                    let list = &feature.list;
                    let (pos, chunk_index) = *cursor;
                    // The list's earlier chunks are consumed by now, so its current one is this
                    // block's or a later one.
                    if list.chunks.get(chunk_index).is_none_or(|c| c.id != chunk) {
                        any |= chunk_index < list.chunks.len();
                        continue;
                    }
                    let chunk_end = list.chunk_range(chunk_index).end;
                    let docs = &list.docs[..chunk_end];
                    let scores = &mut **scores;
                    // With cells that are not read, the feature's postings in the block are
                    // taken cell by cell.
                    let by_cells = cells.filter(|_| !all_live).map(|cells| {
                        (
                            LiveCells {
                                keys: &cells.keys[span.0..span.1],
                                first: first_cell,
                                live,
                            },
                            span.2,
                            none_live,
                        )
                    });
                    let pos = feature.accumulate(docs, pos, block, scores, by_cells);
                    *cursor = (pos, chunk_index + usize::from(pos == chunk_end));
                    any |= pos < list.docs.len();
                }
                // Offer the block's documents to the selection. With no cell read, no score
                // was added; else the scores of the cells that are not read are 0.
                if !none_live {
                    let len = (block_end - block_start) as usize;
                    self.offer_past_floor(
                        &mut scores[..len],
                        block_start as usize,
                        (q_norm, &mut floor_dot),
                        &mut top,
                        |cell| all_live || live[cell & (CELLS_PER_BLOCK - 1)],
                    );
                }
                if !any {
                    break;
                }
                block_start = block_end;
            }
        });
        self.matches_of(top)
    }

    /// The features of a query the corpus has, for the blocked scorer.
    fn query_features(
        &self,
        needle_v: CsVecView<f64>,
        q_norm: f64,
        cells: Option<&Cells>,
    ) -> Vec<QueryFeature<'_>> {
        needle_v
            .iter()
            .filter_map(|(feature, &q_weight)| {
                let list = self.postings.get(feature)?;
                let products = list.products(q_weight);
                Some(QueryFeature {
                    list,
                    products,
                    per_unit: q_weight / q_norm,
                    chunk_base: self.postings.chunk_offsets[feature],
                    cells: cells.map_or(0..0, |cells| {
                        cells.offsets[feature]..cells.offsets[feature + 1]
                    }),
                })
            })
            .collect()
    }

    /// The selection as matches, best first.
    fn matches_of(&self, top: Top) -> Vec<MatchEntry<'_>> {
        top.into_sorted()
            .into_iter()
            .map(|scored| MatchEntry {
                haystack: self.haystack.get(scored.idx).map_or("", |s| s),
                haystack_idx: scored.idx,
                confidence: round_confidence(scored.sim),
            })
            .collect()
    }

    /// Offers to `top` the documents of `scores` — of documents `first` on, a cell of them after
    /// another — that can be taken in, and clears `scores`. A score of 0.0 is a document that
    /// has none of the query's features, and is passed over. So is one not above `norm *
    /// floor_dot`: `floor_dot` is the selection's floor as a dot product per unit of document
    /// norm, slightly lowered, so that such a document is certainly below the floor as a
    /// similarity; it is kept up to date here, and is negative infinity while the selection is
    /// not full. The cells `is_read` is false for were not read, and are 0.0 already.
    ///
    /// Once the selection is full, nearly no document is taken in — some 300 of a million for
    /// a query — so a cell is first tested as a whole, without a branch per document, which the
    /// compiler vectorizes, and against the norms as `f32`s, which are half the bytes to read;
    /// only a cell with a document past the floor is gone over again, with the exact norms.
    #[inline]
    fn offer_past_floor(
        &self,
        scores: &mut [f64],
        first: usize,
        (q_norm, floor_dot): (f64, &mut f64),
        top: &mut Top,
        is_read: impl Fn(usize) -> bool,
    ) {
        const CELL: usize = 1 << CELL_BITS;
        let norms = &self.haystack_norm[first..first + scores.len()];
        let lows = &self.low_norms[first..first + scores.len()];
        let mut offer_cell =
            |cell: usize, scores: &mut [f64], norms: &[f64], lows: &[f32]| {
                let floor = *floor_dot;
                // Tested against the lowered norms: for a floor not below 0, a score not above
                // `low * floor` is not above `norm * floor` either, and a score of 0.0 is above
                // neither. A negative floor — the selection not full yet, or a corpus of negative
                // weights — sends the cell to the test of each document.
                // Bitwise, not lazy: a branch would keep the loop from being vectorized.
                #[allow(clippy::needless_bitwise_bool)]
                let any_past = floor < 0.0
                    || scores.iter().zip(lows).fold(false, |any, (&score, &low)| {
                        any | (score > f64::from(low) * floor)
                    });
                if !any_past {
                    scores.fill(0.0);
                    return;
                }
                // The cell's documents that may be past the floor, as a bit each — made without
                // a branch, as which of them are is not to be predicted — and then those alone
                // are gone over, against the exact norms and the floor as it is by then.
                #[allow(clippy::needless_bitwise_bool)]
                let mut past = scores.iter().zip(lows).enumerate().fold(
                    0u64,
                    |past, (offset, (&score, &low))| {
                        let may =
                            (score != 0.0) & ((floor < 0.0) | (score > f64::from(low) * floor));
                        past | (u64::from(may) << offset)
                    },
                );
                while past != 0 {
                    let offset = past.trailing_zeros() as usize;
                    past &= past - 1;
                    let (score, norm) = (scores[offset], norms[offset]);
                    if score > norm * *floor_dot {
                        let doc = first + cell * CELL + offset;
                        if top.offer(similarity(score, q_norm, norm), doc) {
                            // Lowered whichever its sign (a corpus of negative weights is scanned).
                            let dot = top.floor() * q_norm;
                            *floor_dot = dot - dot.abs() * 1e-9;
                        }
                    }
                }
                scores.fill(0.0);
            };
        // Whole cells as arrays, so that their length is known where they are gone over and
        // cleared; then the few documents after the last whole cell.
        let (cells, rest) = scores.as_chunks_mut::<CELL>();
        let (cell_norms, rest_norms) = norms.as_chunks::<CELL>();
        let (cell_lows, rest_lows) = lows.as_chunks::<CELL>();
        let whole = cells.len();
        for (cell, ((scores, norms), lows)) in
            cells.iter_mut().zip(cell_norms).zip(cell_lows).enumerate()
        {
            if is_read(cell) {
                offer_cell(cell, scores, norms, lows);
            }
        }
        if !rest.is_empty() && is_read(whole) {
            offer_cell(whole, rest, rest_norms, rest_lows);
        }
    }

    /// The reference scorer: term-at-a-time over a corpus-wide score array, then the documents
    /// offered to the selection (see [`Self::offer_past_floor`]).
    fn top_k_matches_scan(
        &self,
        needle_v: CsVecView<f64>,
        q_norm: f64,
        limit: Limit,
    ) -> Vec<MatchEntry<'_>> {
        if limit.top_k == 0 || q_norm == 0.0 {
            return Vec::new();
        }
        SCRATCH.with(|cell| {
            let ScoreScratch { scores } = &mut *cell.borrow_mut();
            if scores.len() < self.n_docs {
                scores.resize(self.n_docs.next_power_of_two(), 0.0);
            }
            // A document is below `n_docs`, and so below the length: masked with `mask` it is
            // the same, and the compiler sees it is within `scores`.
            let mask = scores.len() - 1;
            let scores = &mut scores[..=mask];
            // Accumulate dot products: for each query feature, add q_weight * d_weight to every
            // document carrying that feature.
            for (feature, &q_weight) in needle_v.iter() {
                let Some(list) = self.postings.get(feature) else {
                    continue;
                };
                let products = list.products(q_weight);
                let (products, code_mask) = masked(&products);
                let mut add = |doc: u32, product: f64| {
                    scores[doc as usize & mask] += product;
                };
                for (index, chunk) in list.chunks.iter().enumerate() {
                    let base = chunk.id << CHUNK_BITS;
                    let range = list.chunk_range(index);
                    let docs = &list.docs[range.clone()];
                    // Most n-grams occur once per document, so a single weight is the usual
                    // case; otherwise one loop per code width.
                    match (products, list.codes) {
                        (&[product], _) => {
                            for &doc in docs {
                                add(base | u32::from(doc), product);
                            }
                        }
                        (_, CodeSlice::Narrow(codes)) => {
                            for (&doc, &code) in docs.iter().zip(&codes[range]) {
                                add(
                                    base | u32::from(doc),
                                    products[usize::from(code) & code_mask],
                                );
                            }
                        }
                        (_, CodeSlice::Wide(codes)) => {
                            for (&doc, &code) in docs.iter().zip(&codes[range]) {
                                add(
                                    base | u32::from(doc),
                                    products[usize::from(code) & code_mask],
                                );
                            }
                        }
                    }
                }
            }

            let mut top = Top::new(limit);
            let mut floor_dot = f64::NEG_INFINITY;
            self.offer_past_floor(
                &mut scores[..self.n_docs],
                0,
                (q_norm, &mut floor_dot),
                &mut top,
                |_| true,
            );
            self.matches_of(top)
        })
    }

    /// Does nothing: what it made ready — the cell bounds of a large corpus — is now made when
    /// the matcher is built and when it is read back.
    #[deprecated(
        since = "0.4.0",
        note = "a matcher is ready to search once built or read back; the call can be removed"
    )]
    pub fn prepare(&self) {}

    /// Finds the top-k matches for a single needle string.
    ///
    /// Returns a [`Needle`] containing the query and its ranked matches: by similarity, and of
    /// two documents of the same similarity the one earlier in the corpus first. Which
    /// documents are returned does not depend on anything else — of several of the same
    /// similarity at the end of the `top_k`, the earliest in the corpus are.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    pub fn find<'a>(&'a self, needle: &'a str, top_k: usize) -> Result<Needle<'a>, MatcherError> {
        let (needle_v, q_norm) = self.query_vector(needle);
        let matches = self.top_k_matches(needle_v.view(), q_norm, Limit::top(top_k));
        Ok(Needle { needle, matches })
    }

    /// [`Self::find`], with every document as similar to the needle as the last of the `top_k`:
    /// where the cut after `top_k` would run through documents of one similarity — the same
    /// words in another order, or whatever else gives the same n-grams — all of them are
    /// returned, so that none is left out for its place in the corpus. No more than `at_most`
    /// matches in all (and no fewer than `top_k`, where the corpus has them): beyond that the
    /// earliest in the corpus are kept, as [`Self::find`] keeps them.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    pub fn find_with_ties<'a>(
        &'a self,
        needle: &'a str,
        top_k: usize,
        at_most: usize,
    ) -> Result<Needle<'a>, MatcherError> {
        let (needle_v, q_norm) = self.query_vector(needle);
        let limit = Limit {
            top_k,
            with_ties: Some(at_most),
        };
        let matches = self.top_k_matches(needle_v.view(), q_norm, limit);
        Ok(Needle { needle, matches })
    }

    /// Returns the indices of active TF-IDF features for a needle.
    ///
    /// Useful for debugging and understanding which n-grams are matched.
    #[must_use]
    pub fn features(&self, needle: &str) -> Vec<usize> {
        self.needle_feature_counts(needle)
            .into_iter()
            .map(|(feature, _)| feature)
            .collect()
    }

    /// Finds the top-k matches for each of several needle strings: [`Self::find`] for each,
    /// returned in the order of the needles. Each needle is searched on its own, so its matches
    /// do not depend on the others.
    ///
    /// The needles are searched in parallel on rayon's current pool — the global one, or the
    /// pool this is called within (`ThreadPool::install`), which limits the threads it uses.
    /// Each search runs on one thread, so a batch takes as long as its share of searches per
    /// thread.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    pub fn find_many<'a>(
        &'a self,
        needles: impl Into<Vec<&'a str>>,
        top_k: usize,
    ) -> Result<Vec<Needle<'a>>, MatcherError> {
        use rayon::prelude::*;
        needles
            .into()
            .into_par_iter()
            .map(|needle| self.find(needle, top_k))
            .collect()
    }
}
