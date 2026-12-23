//! Top-k retrieval over a large corpus of personal names — the workload of a screening engine:
//! millions of short documents, a few n-grams (`ov_`, `ich`, `and`) in a large part of them, and
//! queries that are either a name of the corpus slightly misspelt or a name that is not there.
//!
//! The corpus is synthetic and deterministic by default. A corpus of one's own, one document
//! per line, is taken from the file `TFIDF_BENCH_CORPUS` names, and the queries from
//! `TFIDF_BENCH_QUERIES` (else they are made from the corpus). `TFIDF_BENCH_DOCS` sets the size
//! of the synthetic corpus (default 1,000,000).
//!
//! ```text
//! cargo bench --bench names
//! cargo bench --bench names -- --save-baseline before     # then, after a change:
//! cargo bench --bench names -- --baseline before
//! ```

use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use tf_idf_matcher::TFIDFMatcher;

#[path = "common/names_corpus.rs"]
mod names_corpus;

use names_corpus::{lines_of, queries_from, synthetic_corpus};

fn bench_names(c: &mut Criterion) {
    const QUERIES: usize = 200;
    let corpus = match std::env::var("TFIDF_BENCH_CORPUS") {
        Ok(path) if !path.is_empty() => lines_of(&path),
        _ => synthetic_corpus(
            std::env::var("TFIDF_BENCH_DOCS")
                .ok()
                .and_then(|n| n.parse().ok())
                .unwrap_or(1_000_000),
        ),
    };
    let (hit, miss) = queries_from(&corpus, QUERIES);
    let mut sets = vec![("hit", hit), ("miss", miss)];
    if let Ok(path) = std::env::var("TFIDF_BENCH_QUERIES") {
        sets = vec![("given", lines_of(&path))];
    }
    eprintln!("corpus: {} documents", corpus.len());

    let mut group = c.benchmark_group("names");
    group.sample_size(10);
    if std::env::var("TFIDF_BENCH_BUILD").is_ok() {
        group.bench_function("build", |b| {
            b.iter(|| TFIDFMatcher::new(corpus.iter().map(String::as_str), 3).unwrap());
        });
    }
    let matcher = TFIDFMatcher::new(corpus.iter().map(String::as_str), 3).unwrap();
    drop(corpus);
    // One iteration is the whole set of queries: divide by its size for the time of one.
    for (name, queries) in &sets {
        for top_k in [30, 70] {
            group.bench_function(format!("{name}/top{top_k}/{}q", queries.len()), |b| {
                b.iter(|| {
                    for query in queries {
                        let _ = black_box(matcher.find(black_box(query), top_k).unwrap());
                    }
                });
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_names);
criterion_main!(benches);
