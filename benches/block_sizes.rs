//! The time of a query with the blocked scorer's block at the size this was built with: run by
//! `benches/block_sizes.sh`, which builds it once for each size (`TFIDF_BLOCK_BITS`) and puts
//! the results side by side.
//!
//! On the synthetic corpus of the `names` benchmark at the sizes `TFIDF_BENCH_SIZES` lists
//! (default `100000,1000000`), 200 `hit` and 200 `miss` queries, top 30, one after another on one
//! thread: the best of 7 runs, in microseconds per query.

#[path = "common/names_corpus.rs"]
mod names_corpus;

use names_corpus::{queries_from, synthetic_corpus};
use std::hint::black_box;
use std::time::Instant;
use tf_idf_matcher::TFIDFMatcher;

fn main() {
    let sizes: Vec<usize> = std::env::var("TFIDF_BENCH_SIZES")
        .unwrap_or_else(|_| "100000,1000000".to_owned())
        .split(',')
        .map(|size| {
            size.trim()
                .parse()
                .expect("TFIDF_BENCH_SIZES: sizes, comma-separated")
        })
        .collect();
    let mut line = format!(
        "bits {:>7}",
        // Without the variable, the crate's own size: not named here, where it would go stale.
        option_env!("TFIDF_BLOCK_BITS").unwrap_or("default")
    );
    for size in sizes {
        let corpus = synthetic_corpus(size);
        let (hit, miss) = queries_from(&corpus, 200);
        let matcher = TFIDFMatcher::new(corpus.iter().map(String::as_str), 3).unwrap();
        drop(corpus);
        for (name, queries) in [("hit", &hit), ("miss", &miss)] {
            let run = || {
                let start = Instant::now();
                for query in queries {
                    let _ = black_box(matcher.find(black_box(query), 30).unwrap());
                }
                start.elapsed().as_secs_f64() / queries.len() as f64
            };
            run();
            let best = (0..7).map(|_| run()).fold(f64::MAX, f64::min);
            line += &format!("  {size}/{name} {:>8.1}", best * 1e6);
        }
    }
    println!("{line}");
}
