#![warn(clippy::pedantic)]
use sprs::{CsMat, CsVecView};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::cmp::Ordering::Equal;
use std::collections::BinaryHeap;
use std::sync::Arc;

#[cfg(feature = "serde")]
mod persist;
mod vectorizer;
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

trait Normalize {
    fn normalize(&self) -> Vec<f64>;
}
impl Normalize for CsMat<f64> {
    #[inline]
    fn normalize(&self) -> Vec<f64> {
        self.outer_iterator()
            .map(|row| row.data().iter().map(|x| x * x).sum::<f64>().sqrt())
            .collect()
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
    n_docs: usize,
    ngram_length: usize,
    /// Every posting weight is positive, so a document's running score is nonzero from its first
    /// posting on — the precondition of the blocked scorer (see `top_k_matches`).
    positive_weights: bool,
}

/// Per-thread scratch for the sparse score accumulator, reused across queries so scoring allocates
/// nothing steady-state. `scores` is indexed by document; `touched` lists the documents given a
/// nonzero score this query, so only those are read back and reset (never the whole corpus).
#[derive(Default)]
struct ScoreScratch {
    scores: Vec<f64>,
    touched: Vec<u32>,
}

/// The inverted index, feature-major and flattened. Within a feature the weights take only a
/// handful of values (a weight is the n-gram's count in the document times its idf), so each
/// posting stores its document and the index of its weight in the feature's own value table.
/// And a list is ascending, so its documents are stored as their low 16 bits, with a short
/// directory per feature of where each 65,536-document chunk begins. That is 3 bytes a posting
/// instead of 16 for `(u32, f64)`, which is most of the bytes a query reads.
#[derive(Debug, Clone)]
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

#[cfg(test)]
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

impl<'a> PostingList<'a> {
    /// The list's positions in chunk `index` of `chunks`.
    #[inline]
    fn chunk_range(&self, index: usize) -> std::ops::Range<usize> {
        let end = self
            .chunks
            .get(index + 1)
            .map_or(self.docs.len(), |next| next.start as usize);
        self.chunks[index].start as usize..end
    }

    /// The documents, ascending, each with its position in the list.
    fn documents(self) -> impl Iterator<Item = (usize, u32)> + 'a {
        (0..self.chunks.len()).flat_map(move |index| {
            let base = self.chunks[index].id << CHUNK_BITS;
            self.chunk_range(index)
                .map(move |pos| (pos, base | u32::from(self.docs[pos])))
        })
    }

    /// `q_weight * weight` for each of the feature's weights — the products the scorers add, so
    /// a posting's contribution is the same `f64` as with its weight stored inline.
    fn products(&self, q_weight: f64) -> Vec<f64> {
        self.values
            .iter()
            .map(|&d_weight| q_weight * d_weight)
            .collect()
    }
}

impl Postings {
    /// The postings of documents given as rows of `(feature, count)`, ascending by feature, with
    /// `doc_freqs[feature]` documents per feature and a posting's weight `weight(feature, count)`.
    /// Equal to [`Self::new`] over the transposed weights: documents ascending within a feature,
    /// and each feature's weight table in order of first appearance.
    fn from_rows(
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
        let (&start, &end) = (self.offsets.get(feature)?, self.offsets.get(feature + 1)?);
        let (vstart, vend) = (self.value_offsets[feature], self.value_offsets[feature + 1]);
        Some(PostingList {
            docs: &self.docs[start..end],
            chunks: &self.chunks[self.chunk_offsets[feature]..self.chunk_offsets[feature + 1]],
            codes: match &self.codes {
                Codes::Narrow(codes) => CodeSlice::Narrow(&codes[start..end]),
                Codes::Wide(codes) => CodeSlice::Wide(&codes[start..end]),
            },
            values: &self.values[vstart..vend],
        })
    }
}

/// Documents per block of the blocked scorer: its block-local score array (64 KiB) stays in the L1
/// data cache (a 256 KiB one, in L2, measured ~1% slower on a 2.2M-document corpus).
const BLOCK: u32 = 1 << 13;

/// The documents one query feature touched first, ascending, with their similarities — kept as
/// two arrays so the selection can compare similarities eight at a time.
#[derive(Default)]
struct Bucket {
    docs: Vec<u32>,
    sims: Vec<f64>,
}

/// One query feature's pass over one block of the blocked scorer. A block lies within one chunk
/// of the posting lists, and its bounds are relative to that chunk, like the stored documents.
#[derive(Clone, Copy)]
struct BlockRange {
    start: u32,
    end: u32,
}

impl BlockRange {
    /// Adds `weight(pos)` to the block-local score of each document of `docs` (the block's chunk
    /// of a list, up to the chunk's end) from `pos` on that falls in the block, appending the
    /// documents it is the first to touch to `touched`. Returns the position of the first
    /// document past the block.
    #[inline]
    fn accumulate(
        self,
        docs: &[u16],
        mut pos: usize,
        (scores, touched, n_touched): (&mut [f64], &mut [u32], &mut usize),
        weight: impl Fn(usize) -> f64,
    ) -> usize {
        let mut n = *n_touched;
        while let Some(&doc) = docs.get(pos) {
            let doc = u32::from(doc);
            if doc >= self.end {
                break;
            }
            let local = doc - self.start;
            let score = &mut scores[local as usize];
            // Branch-free: whether a document is fresh is close to a coin toss.
            let fresh = *score == 0.0;
            touched[n] = local;
            n += usize::from(fresh);
            *score += weight(pos);
            pos += 1;
        }
        *n_touched = n;
        pos
    }
}

/// Documents per chunk of the blocked scorer's buckets (see `BlockScratch::chunks`).
const BUCKET_CHUNK: usize = 1 << 12;

/// Corpora up to this many documents (a 256 KiB score array) are scored by the plain scan. On a
/// corpus of names the two scorers take the same time at about 28,000 documents; at 100,000 the
/// blocked one takes half the scan's.
const SCAN_MAX_DOCS: usize = 1 << 15;

/// The blocked scorer's buckets: per query feature, the documents it touched first, with their
/// similarities, ascending.
///
/// A bucket is a run of chunks of [`BUCKET_CHUNK`] documents taken from a shared pool, rather
/// than one growable pair of arrays of its own: which feature touches most documents first
/// differs from query to query, so per-bucket arrays each end up sized for their own worst query,
/// many times what any one query needs — and a thread keeps its scratch for life. The pool is
/// bounded by the largest single query instead.
#[derive(Default)]
struct BucketPool {
    buckets: Vec<PooledBucket>,
    /// Empty chunks, each with room for `BUCKET_CHUNK` documents.
    free: Vec<Bucket>,
}

/// One bucket of a [`BucketPool`]: its full chunks, in order, then the one being filled.
#[derive(Default)]
struct PooledBucket {
    full: Vec<Bucket>,
    /// The chunk being filled; without capacity until the bucket's first document.
    last: Bucket,
}

impl BucketPool {
    /// Make room for `n` (empty) buckets.
    fn prepare(&mut self, n: usize) {
        if self.buckets.len() < n {
            self.buckets.resize_with(n, PooledBucket::default);
        }
    }

    /// Append a document to bucket `bucket`.
    #[inline]
    fn push(&mut self, bucket: usize, doc: u32, sim: f64) {
        let bucket = &mut self.buckets[bucket];
        // Full, or not started: the only time the pool is involved.
        if bucket.last.docs.len() == bucket.last.docs.capacity() {
            Self::next_chunk(bucket, &mut self.free);
        }
        bucket.last.docs.push(doc);
        bucket.last.sims.push(sim);
    }

    /// Give `bucket` an empty chunk to fill, filing the one it had (if any) as full. Kept out of
    /// line: it runs once per `BUCKET_CHUNK` documents, and `push` is the scorer's inner loop.
    #[cold]
    #[inline(never)]
    fn next_chunk(bucket: &mut PooledBucket, free: &mut Vec<Bucket>) {
        let fresh = free.pop().unwrap_or_else(|| Bucket {
            docs: Vec::with_capacity(BUCKET_CHUNK),
            sims: Vec::with_capacity(BUCKET_CHUNK),
        });
        let filled = std::mem::replace(&mut bucket.last, fresh);
        if filled.docs.capacity() != 0 {
            bucket.full.push(filled);
        }
    }

    /// The first `n` buckets' chunks, bucket by bucket.
    fn chunks(&self, n: usize) -> impl Iterator<Item = &Bucket> {
        self.buckets[..n]
            .iter()
            .flat_map(|bucket| bucket.full.iter().chain(std::iter::once(&bucket.last)))
    }

    /// Empty the first `n` buckets, returning their chunks to the pool.
    fn reset(&mut self, n: usize) {
        for bucket in &mut self.buckets[..n] {
            let last = std::mem::take(&mut bucket.last);
            for mut chunk in bucket.full.drain(..).chain(std::iter::once(last)) {
                if chunk.docs.capacity() != 0 {
                    chunk.docs.clear();
                    chunk.sims.clear();
                    self.free.push(chunk);
                }
            }
        }
    }
}

/// Per-thread scratch for the blocked scorer (see `TFIDFMatcher::top_k_matches`).
#[derive(Default)]
struct BlockScratch {
    /// Block-local running scores.
    scores: Vec<f64>,
    /// Block-local documents in first-touch order: the features take their turns at a block, so
    /// those a feature touched first are a run of it (see `runs`).
    touched: Vec<u32>,
    /// Per query feature: where the run of documents it touched first ends in `touched`.
    runs: Vec<usize>,
    /// Per query feature: the documents it touched first, with their similarities.
    buckets: BucketPool,
    /// Per query feature: the position reached in its posting list, and the chunk it is in.
    cursors: Vec<(usize, usize)>,
    /// Per query feature: what a document must exceed to be filed under it.
    bounds: Bounds,
}

/// Per query feature, a similarity that a document filed under the feature must exceed to enter
/// the selection's heap.
///
/// The selection reads the documents by first feature, then by document, and once its heap is
/// full a document enters only by beating the heap's minimum — which is at least the `top_k`-th
/// highest similarity among any documents read before it. The documents already filed under a
/// feature, or under an earlier one, are read before a later document of that feature; so the
/// `top_k`-th highest similarity among one such feature's documents is a bound a later document
/// must beat, and one that does not would never enter the heap: leaving it out of its bucket
/// changes nothing the selection does.
#[derive(Default)]
struct Bounds {
    /// Per feature, the `top_k` highest similarities among the documents filed under it so far
    /// (a min-heap).
    best: Vec<BinaryHeap<Scored>>,
    /// The bound itself; negative infinity while no bucket up to the feature's holds `top_k`.
    sim: Vec<f64>,
    /// The bound as a dot product per unit of document norm, slightly lowered: a score not
    /// above `norm * dot[feature]` is certainly not above the bound as a similarity.
    dot: Vec<f64>,
}

impl Bounds {
    fn reset(&mut self, n: usize) {
        if self.best.len() < n {
            self.best.resize_with(n, BinaryHeap::new);
        }
        for heap in &mut self.best[..n] {
            heap.clear();
        }
        self.sim.clear();
        self.sim.resize(n, f64::NEG_INFINITY);
        self.dot.clear();
        self.dot.resize(n, f64::NEG_INFINITY);
    }

    /// Whether a document of norm `d_norm` whose dot product with the query is `score` is
    /// certainly not above feature `feature`'s bound — told without the division a similarity
    /// takes.
    #[inline]
    fn rules_out(&self, feature: usize, score: f64, d_norm: f64) -> bool {
        score <= d_norm * self.dot[feature]
    }

    /// Note a document of similarity `sim` filed under `feature`, for a query of norm `q_norm`:
    /// once the feature has `top_k` documents, the lowest of its `top_k` best is its bound.
    fn filed(&mut self, feature: usize, sim: f64, top_k: usize, q_norm: f64) {
        let heap = &mut self.best[feature];
        if heap.len() < top_k {
            heap.push(Scored { sim, idx: 0 });
        } else if heap.peek().is_some_and(|min| sim > min.sim) {
            heap.pop();
            heap.push(Scored { sim, idx: 0 });
        }
        if heap.len() == top_k
            && let Some(min) = heap.peek()
            && min.sim > self.sim[feature]
        {
            self.sim[feature] = min.sim;
            self.dot[feature] = min.sim * q_norm * (1.0 - 1e-9);
        }
    }

    /// Carry each feature's bound over to the later features.
    fn propagate(&mut self) {
        let (mut sim, mut dot) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (s, d) in self.sim.iter_mut().zip(&mut self.dot) {
            if *s > sim {
                (sim, dot) = (*s, *d);
            } else {
                (*s, *d) = (sim, dot);
            }
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<ScoreScratch> = RefCell::new(ScoreScratch::default());
    static BLOCK_SCRATCH: RefCell<BlockScratch> = RefCell::new(BlockScratch::default());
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
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed comparison for min-heap behavior
        other.sim.partial_cmp(&self.sim).unwrap_or(Equal)
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl TFIDFMatcher {
    fn text_into_ngrams(text: &str, n: usize) -> String {
        // Pre-calculate capacity: text length + underscores + 2 boundary chars
        let word_count = text.split_whitespace().count();
        let estimated_len = text.len() + word_count.saturating_sub(1) + 2;
        let mut chars = Vec::with_capacity(estimated_len);

        // Build character sequence: _word1_word2_
        chars.push('_');
        let mut first = true;
        for word in text.split_whitespace() {
            if !first {
                chars.push('_');
            }
            first = false;
            chars.extend(word.chars().flat_map(char::to_lowercase));
        }
        chars.push('_');

        if chars.len() < n {
            return String::new();
        }

        // Estimate result capacity: ~(n+1) chars per n-gram including space
        let ngram_count = chars.len() - n + 1;
        let mut result = String::with_capacity(ngram_count * (n + 1));

        for i in 0..=chars.len() - n {
            // Skip n-grams that cross word boundaries (have _ in middle)
            if n > 2 && chars[i + 1..i + n - 1].contains(&'_') {
                continue;
            }
            if !result.is_empty() {
                result.push(' ');
            }
            result.extend(&chars[i..i + n]);
        }
        result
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
        let (fitted, rows, doc_freqs) = Vectorizer::fit_counts_with(haystack.len(), |i| {
            Self::text_into_ngrams(&haystack[i], ngram_length)
        });
        let n_docs = rows.len();
        // A posting's weight is its count times the feature's idf — the value `transform` stores —
        // so the norms and postings are built straight from the counts, with no matrix between.
        let idf: Vec<f64> = doc_freqs
            .iter()
            .map(|&df| Vectorizer::idf(n_docs, df))
            .collect();
        let weight = |id: u32, count: u32| f64::from(count) * idf[id as usize];
        let haystack_norm: Vec<f64> = rows
            .iter()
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
        let positive_weights = rows
            .iter()
            .flat_map(|row| vectorizer::counts(row))
            .all(|(id, count)| weight(id, count) > 0.0);
        let postings = Postings::from_rows(&rows, &doc_freqs, weight);
        drop(rows);
        Ok(Self {
            haystack,
            fitted,
            postings,
            haystack_norm,
            n_docs,
            ngram_length,
            positive_weights,
        })
    }

    /// Score a query's sparse TF-IDF vector against the corpus via the inverted index and return the
    /// top-`top_k` `(document, cosine similarity)` matches, highest first. Only documents sharing a
    /// feature with the query are visited; the per-thread accumulator is reset in place afterwards.
    /// Top-k by cosine similarity. Same result as [`Self::top_k_matches_scan`], computed in
    /// cache-sized blocks of documents.
    ///
    /// The scan accumulates each query feature's postings into a corpus-wide score array — a
    /// cache miss per posting on a large corpus — then streams the touched documents, in
    /// first-touch order, through a size-`top_k` heap whose tie-breaking depends on that order.
    /// Here each block of documents is scored over all the features (in the same feature order,
    /// so every score is the same floating-point sum) in a block-local array; each document is
    /// filed under the feature that touched it first. The scan's first-touch order is exactly
    /// "by first feature, then by document", which is reading those buckets in feature order,
    /// so the heap sees the same scores in the same order — less the documents that would not
    /// have entered it (see [`Bounds`]), which are not filed at all.
    fn top_k_matches<'a>(
        &'a self,
        needle_v: CsVecView<f64>,
        q_norm: f64,
        top_k: usize,
    ) -> Vec<MatchEntry<'a>> {
        if top_k == 0 || q_norm == 0.0 {
            return Vec::new();
        }
        // A zero or negative weight could bring a running score back to 0.0, which the scan
        // would read as a fresh touch; keep its exact behaviour for such corpora and queries.
        // A small corpus's score array fits in cache, where the plain scan is cheaper.
        if self.n_docs <= SCAN_MAX_DOCS
            || !self.positive_weights
            || needle_v.iter().any(|(_, &q)| q <= 0.0)
        {
            return self.top_k_matches_scan(needle_v, q_norm, top_k);
        }
        let features: Vec<(PostingList<'_>, Vec<f64>)> = needle_v
            .iter()
            .filter_map(|(feature, &q_weight)| {
                let list = self.postings.get(feature)?;
                let products = list.products(q_weight);
                Some((list, products))
            })
            .collect();
        BLOCK_SCRATCH.with(|cell| {
            let BlockScratch {
                scores,
                touched,
                runs,
                buckets,
                cursors,
                bounds,
            } = &mut *cell.borrow_mut();
            bounds.reset(features.len());
            scores.resize(BLOCK as usize, 0.0);
            runs.clear();
            runs.resize(features.len(), 0);
            // One spare slot: a posting of an already touched document is written (and not
            // counted) past the last one.
            touched.resize(BLOCK as usize + 1, 0);
            let mut n_touched = 0usize;
            buckets.prepare(features.len());
            cursors.clear();
            cursors.resize(features.len(), (0, 0));

            // Document ids are `u32` (checked at construction), so the block bounds are too.
            let n_docs = u32::try_from(self.n_docs).expect("corpus exceeds u32");
            let mut block_start = 0u32;
            while block_start < n_docs {
                let block_end = block_start.saturating_add(BLOCK).min(n_docs);
                let mut any = false;
                // A block is within one chunk (`BLOCK` divides the chunk size).
                let chunk = block_start >> CHUNK_BITS;
                let base = chunk << CHUNK_BITS;
                for (((list, products), cursor), run_end) in
                    features.iter().zip(cursors.iter_mut()).zip(runs.iter_mut())
                {
                    let (pos, chunk_index) = *cursor;
                    // The list's earlier chunks are consumed by now, so its current one is this
                    // block's or a later one.
                    if list.chunks.get(chunk_index).is_none_or(|c| c.id != chunk) {
                        any |= chunk_index < list.chunks.len();
                        *run_end = n_touched;
                        continue;
                    }
                    let chunk_end = list.chunk_range(chunk_index).end;
                    let docs = &list.docs[..chunk_end];
                    let block = BlockRange {
                        start: block_start - base,
                        end: block_end - base,
                    };
                    let state = (&mut scores[..], &mut touched[..], &mut n_touched);
                    // Most n-grams occur once per document, so a single weight is the usual case;
                    // otherwise one loop per code width, so the width is not tested per posting.
                    let pos = match (products.as_slice(), list.codes) {
                        (&[product], _) => block.accumulate(docs, pos, state, |_| product),
                        (_, CodeSlice::Narrow(codes)) => {
                            block.accumulate(docs, pos, state, |pos| {
                                products[usize::from(codes[pos])]
                            })
                        }
                        (_, CodeSlice::Wide(codes)) => block
                            .accumulate(docs, pos, state, |pos| products[usize::from(codes[pos])]),
                    };
                    *cursor = (pos, chunk_index + usize::from(pos == chunk_end));
                    any |= pos < list.docs.len();
                    *run_end = n_touched;
                }
                // File the block's documents under their first features — those that could enter
                // the selection's heap, which nearly none can (see `Bounds`). The similarity is
                // computed here, where the block's norms are read nearly in order, rather than
                // in the bucket order of the selection below.
                let mut run_start = 0usize;
                for (feature, &run_end) in runs.iter().enumerate() {
                    for &local in &touched[run_start..run_end] {
                        let doc = block_start + local;
                        let score = std::mem::replace(&mut scores[local as usize], 0.0);
                        if bounds.rules_out(feature, score, self.haystack_norm[doc as usize]) {
                            continue;
                        }
                        let sim = self.similarity(score, q_norm, doc as usize);
                        if sim > bounds.sim[feature] {
                            buckets.push(feature, doc, sim);
                            bounds.filed(feature, sim, top_k, q_norm);
                        }
                    }
                    run_start = run_end;
                }
                n_touched = 0;
                bounds.propagate();
                if !any {
                    break;
                }
                block_start = block_end;
            }

            let matches = self.select_top_k(buckets.chunks(features.len()), top_k);
            buckets.reset(features.len());
            matches
        })
    }

    /// The cosine similarity of document `d` with dot product `score` against a query of norm
    /// `q_norm`, exactly as the scan computes it.
    #[inline]
    fn similarity(&self, score: f64, q_norm: f64, d: usize) -> f64 {
        let denom = q_norm * self.haystack_norm[d];
        if denom == 0.0 { 0.0 } else { score / denom }
    }

    /// The streaming top-k over the buckets' documents in first-touch order (bucket by bucket):
    /// the scan's heap, fed the same similarities in the same order.
    ///
    /// Once the heap is full a document enters only if its similarity beats the heap's minimum,
    /// which never decreases; so runs of eight that cannot beat it are skipped with one vector
    /// comparison, and only possible entrants take the heap path.
    fn select_top_k<'b>(
        &self,
        buckets: impl Iterator<Item = &'b Bucket>,
        top_k: usize,
    ) -> Vec<MatchEntry<'_>> {
        let mut heap: BinaryHeap<Scored> = BinaryHeap::with_capacity(top_k + 1);
        for Bucket { docs, sims } in buckets {
            let mut i = 0;
            while i < sims.len() {
                if heap.len() < top_k {
                    heap.push(Scored {
                        sim: sims[i],
                        idx: docs[i] as usize,
                    });
                    i += 1;
                    continue;
                }
                let Some(min) = heap.peek().map(|entry| entry.sim) else {
                    break; // top_k == 0
                };
                while let Some(run) = sims.get(i..i + 8) {
                    // Counted rather than short-circuited, so it compiles to vector compares.
                    if run.iter().map(|&sim| u8::from(sim > min)).sum::<u8>() > 0 {
                        break;
                    }
                    i += 8;
                }
                let Some(&sim) = sims.get(i) else {
                    break;
                };
                if sim > min {
                    heap.pop();
                    heap.push(Scored {
                        sim,
                        idx: docs[i] as usize,
                    });
                }
                i += 1;
            }
        }
        heap.into_sorted_vec()
            .into_iter()
            .map(|scored| MatchEntry {
                haystack: self.haystack.get(scored.idx).map_or("", |s| s),
                haystack_idx: scored.idx,
                confidence: round_confidence(scored.sim),
            })
            .collect()
    }

    /// The reference scorer: term-at-a-time over a corpus-wide score array, then a streaming
    /// top-k over the documents in first-touch order.
    fn top_k_matches_scan<'a>(
        &'a self,
        needle_v: CsVecView<f64>,
        q_norm: f64,
        top_k: usize,
    ) -> Vec<MatchEntry<'a>> {
        if top_k == 0 || q_norm == 0.0 {
            return Vec::new();
        }
        SCRATCH.with(|cell| {
            let ScoreScratch { scores, touched } = &mut *cell.borrow_mut();
            if scores.len() < self.n_docs {
                scores.resize(self.n_docs, 0.0);
            }
            // Accumulate dot products: for each query feature, add q_weight * d_weight to every
            // document carrying that feature, recording first-touch so the reset stays sparse.
            for (feature, &q_weight) in needle_v.iter() {
                let Some(list) = self.postings.get(feature) else {
                    continue;
                };
                macro_rules! accumulate {
                    ($codes:expr) => {
                        for (pos, doc) in list.documents() {
                            let score = &mut scores[doc as usize];
                            if *score == 0.0 {
                                touched.push(doc);
                            }
                            *score += q_weight * list.values[usize::from($codes[pos])];
                        }
                    };
                }
                match list.codes {
                    CodeSlice::Narrow(codes) => accumulate!(codes),
                    CodeSlice::Wide(codes) => accumulate!(codes),
                }
            }

            let mut heap: BinaryHeap<Scored> = BinaryHeap::with_capacity(top_k + 1);
            for &doc in touched.iter() {
                let d = doc as usize;
                let denom = q_norm * self.haystack_norm[d];
                let sim = if denom == 0.0 { 0.0 } else { scores[d] / denom };
                scores[d] = 0.0; // reset in place; `touched` is cleared below
                let entry = Scored { sim, idx: d };
                if heap.len() < top_k {
                    heap.push(entry);
                } else if heap
                    .peek()
                    .is_some_and(|min_entry| entry.sim > min_entry.sim)
                {
                    heap.pop();
                    heap.push(entry);
                }
            }
            touched.clear();

            heap.into_sorted_vec()
                .into_iter()
                .map(|scored| MatchEntry {
                    haystack: self.haystack.get(scored.idx).map_or("", |s| s),
                    haystack_idx: scored.idx,
                    confidence: round_confidence(scored.sim),
                })
                .collect()
        })
    }

    /// Finds the top-k matches for a single needle string.
    ///
    /// Returns a [`Needle`] containing the query and its ranked matches.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    ///
    /// # Panics
    /// Panics if the TF-IDF transformation returns an empty result (should not happen).
    pub fn find<'a>(&'a self, needle: &'a str, top_k: usize) -> Result<Needle<'a>, MatcherError> {
        let needle_ngrams = Self::text_into_ngrams(needle, self.ngram_length);
        let needles_tfidf = self.fitted.transform([needle_ngrams.as_str()]);
        let needle_v = needles_tfidf.outer_view(0).unwrap();
        let q_norm = needles_tfidf.normalize()[0];
        let matches = self.top_k_matches(needle_v, q_norm, top_k);
        Ok(Needle { needle, matches })
    }

    /// Returns the indices of active TF-IDF features for a needle.
    ///
    /// Useful for debugging and understanding which n-grams are matched.
    ///
    /// # Panics
    /// Panics if the TF-IDF transformation returns an empty result (should not happen).
    #[must_use]
    pub fn features(&self, needle: &str) -> Vec<usize> {
        let needle_ngrams = Self::text_into_ngrams(needle, self.ngram_length);
        self.fitted
            .transform([needle_ngrams.as_str()])
            .outer_view(0)
            .expect("Outer view failed")
            .indices()
            .to_vec()
    }

    /// Finds the top-k matches for multiple needle strings.
    ///
    /// More efficient than calling [`find`](Self::find) repeatedly due to
    /// batched TF-IDF transformation and heap-based top-k selection.
    ///
    /// # Errors
    /// Currently infallible; the `Result` is retained for API stability (see [`MatcherError`]).
    ///
    /// # Panics
    /// Panics if the TF-IDF transformation returns fewer rows than expected.
    pub fn find_many<'a>(
        &'a self,
        needles: impl Into<Vec<&'a str>>,
        top_k: usize,
    ) -> Result<Vec<Needle<'a>>, MatcherError> {
        let needles: Vec<&str> = needles.into();
        let needle_ngrams: Vec<String> = needles
            .iter()
            .map(|needle| Self::text_into_ngrams(needle, self.ngram_length))
            .collect();
        let needles_tfidf = self.fitted.transform(&needle_ngrams);
        let needles_norm = needles_tfidf.normalize();

        let mut results = Vec::with_capacity(needles.len());
        for (i, &needle) in needles.iter().enumerate() {
            let needle_vec: CsVecView<f64> = needles_tfidf.outer_view(i).unwrap();
            let matches = self.top_k_matches(needle_vec, needles_norm[i], top_k);
            results.push(Needle { needle, matches });
        }

        Ok(results)
    }
}
