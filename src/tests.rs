use super::*;

/// Compile-time assertion that the matcher is shareable across threads. This is the reason the
/// crate previously depended on a linfa fork; the in-crate vectorizer guarantees it by construction.
#[test]
fn matcher_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<TFIDFMatcher>();
}

#[test]
fn test_text_into_ngrams() {
    let result = TFIDFMatcher::text_into_ngrams("abcde", 2);
    assert_eq!(result, "_a ab bc cd de e_");

    let result = TFIDFMatcher::text_into_ngrams("abc de", 2);
    assert_eq!(result, "_a ab bc c_ _d de e_");

    let result = TFIDFMatcher::text_into_ngrams("lets get rusty", 3);
    assert_eq!(result, "_le let ets ts_ _ge get et_ _ru rus ust sty ty_");
}

#[test]
fn test_ngrams_shorter_than_n() {
    assert_eq!(TFIDFMatcher::text_into_ngrams("a", 2), "_a a_");
}

#[test]
fn test_text_into_ngrams_lowercase_and_join() {
    let result = TFIDFMatcher::text_into_ngrams("AbCd", 2);
    assert_eq!(result, "_a ab bc cd d_");
}

#[test]
fn test_tfidf_matcher_find_short() {
    let matcher = TFIDFMatcher::new(["adf"], 2).expect("Failed to create matcher");
    let result = matcher.find("atf", 2).expect("find failed");
    println!("{result:?}");
    assert!(result.matches[0].confidence >= 0.7);
}

#[test]
fn test_tfidf_matcher_find() {
    let matcher =
        TFIDFMatcher::new(["testddd", "testing", "example"], 3).expect("Failed to create matcher");
    let result = matcher.find("testddd", 2).expect("find failed");

    println!("{result:?}");
    // The top match for "test" should be itself with 100.0 confidence
    assert!(!result.matches.is_empty());
    assert_eq!(result.matches[0].haystack, "testddd");
    assert_eq!(result.matches[0].haystack_idx, 0);
    assert!(result.matches[0].confidence >= 0.99);

    // The second match should be "testing" with confidence greater than 0 and less than 100
    let second = &result.matches[1];
    assert_eq!(second.haystack, "testing");
    assert!(second.confidence > 0.);
    assert!(second.confidence < 1.);
}

#[test]
fn test_tfidf_matcher_find_many() {
    let matcher =
        TFIDFMatcher::new(["test", "testing", "example"], 3).expect("Failed to create matcher");
    let results = matcher
        .find_many(["test", "example"], 1)
        .expect("find_many failed");

    // There should be one match per needle
    assert_eq!(results.len(), 2);

    // First needle "test" matches "test"
    assert_eq!(results[0].needle, "test");
    let first_match = &results[0].matches[0];
    assert_eq!(first_match.haystack, "test");
    assert!(first_match.confidence >= 0.99);

    // Second needle "example" matches "example"
    assert_eq!(results[1].needle, "example");
    let second_match = &results[1].matches[0];
    assert_eq!(second_match.haystack, "example");
    assert!((second_match.confidence - 1.).abs() < 1e-8);
}

#[test]
fn test_features_count() {
    let matcher = TFIDFMatcher::new(["test", "testing"], 2).expect("Failed to create matcher");
    let feature_indices = matcher.features("test");
    // "test" has 5 bigrams: "_t", "te", "es", "st", "t_"
    println!("{feature_indices:?}");
    assert_eq!(feature_indices.len(), 5);
}

#[test]
fn test_bench() {
    let matcher = TFIDFMatcher::new(
        [
            "Joe Biden",
            "Donald Trump",
            "Barack Obama",
            "Angela Merkel",
            "Vladimir Putin",
            "Volodymyr Zelensky",
            "Emmanuel Macron",
            "Xi Jinping",
            "Narendra Modi",
        ],
        3,
    )
    .unwrap();
    let result = matcher.find("putinvladimir", 2).expect("find failed");
    println!("{result:?}");
    assert_eq!(result.matches[0].haystack, "Vladimir Putin");
}

/// The blocked scorer must return exactly what the reference scan does — the same documents with
/// the same confidences in the same order — including among tied scores (word-permuted names have
/// identical n-gram vectors) and across block boundaries.
#[test]
fn blocked_scorer_matches_scan() {
    let syllables = [
        "an", "iv", "pe", "tro", "ov", "ser", "gei", "al", "ex", "san", "dr", "mi", "kha", "il",
        "ova", "na", "ta", "li", "ya", "ko", "va", "le", "ni", "ra", "mo",
    ];
    // Small deterministic LCG, so the corpus is the same on every run.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % n
    };
    let word = |next: &mut dyn FnMut(usize) -> usize| -> String {
        (0..2 + next(3))
            .map(|_| syllables[next(syllables.len())])
            .collect()
    };
    let mut corpus: Vec<String> = Vec::new();
    while corpus.len() < super::SCAN_MAX_DOCS + 3 * super::BLOCK as usize + 1234 {
        let words: Vec<String> = (0..=next(3)).map(|_| word(&mut next)).collect();
        corpus.push(words.join(" "));
        if next(4) == 0 {
            // A word-permuted alias: the same n-gram vector, so a tied score.
            let mut permuted = words.clone();
            permuted.reverse();
            corpus.push(permuted.join(" "));
        }
    }
    // As it comes, and sorted: in a sorted corpus the documents next to each other are alike,
    // and the blocked scorer passes over cells of them by their bounds (see `Cells`).
    let mut sorted = corpus.clone();
    sorted.sort();
    for (corpus, with_cells) in [(corpus.clone(), false), (corpus, true), (sorted, true)] {
        for (n, splitting) in [
            (2, Splitting::WithinWords),
            (3, Splitting::WithinWords),
            (3, Splitting::AcrossWords),
            (3, Splitting::WholeString),
        ] {
            let mut matcher = TFIDFMatcher::builder(n)
                .splitting(splitting)
                .build(corpus.iter().cloned())
                .unwrap();
            assert!(matcher.positive_weights);
            // With the cell bounds whatever their share of the postings, and without them.
            let cells = with_cells
                .then(|| super::Cells::build_within(&matcher.postings, &matcher.haystack_norm, 1.0))
                .flatten();
            assert_eq!(cells.is_some(), with_cells);
            matcher.cells = cells;
            for q in 0..90 {
                let needle = if q % 3 == 0 {
                    corpus[next(corpus.len())].clone()
                } else {
                    (0..=next(3))
                        .map(|_| word(&mut next))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let (v, q_norm) = matcher.query_vector(&needle);
                let v = v.view();
                for top_k in [1, 5, 30, 200] {
                    let key = |m: &MatchEntry| (m.haystack_idx, m.confidence.to_bits());
                    // The best `top_k`; with the ties of the last, however many; and with them
                    // up to a few more than `top_k`.
                    let mut found = Vec::new();
                    for with_ties in [None, Some(usize::MAX), Some(top_k + 3)] {
                        let limit = super::Limit { top_k, with_ties };
                        let blocked: Vec<_> = matcher
                            .top_k_matches(v, q_norm, limit)
                            .iter()
                            .map(key)
                            .collect();
                        let scan: Vec<_> = matcher
                            .top_k_matches_scan(v, q_norm, limit)
                            .iter()
                            .map(key)
                            .collect();
                        assert_eq!(blocked, scan, "{needle:?} n={n} {limit:?}");
                        found.push(blocked);
                    }
                    // The ties come after the `top_k`, which are the same with them or without.
                    let (best, with_ties, with_some) = (&found[0], &found[1], &found[2]);
                    assert_eq!(
                        with_ties[..best.len()],
                        best[..],
                        "{needle:?} n={n} top_k={top_k}"
                    );
                    assert_eq!(
                        with_some[..],
                        with_ties[..with_ties.len().min(top_k + 3)],
                        "{needle:?} n={n} top_k={top_k}"
                    );
                }
            }
        }
    }
}

/// The dictionary-encoded postings must decode to exactly the `(document, weight)` pairs of the
/// TF-IDF matrix, transposed.
#[test]
fn postings_round_trip() {
    let names = [
        "ivan petrov",
        "petrov ivan",
        "aaa aaa aaa",
        "anna maria anna",
        "mohammed al mohammed",
        "x",
        "",
    ];
    // Runs of one letter give its n-gram a different count, so a different weight, in each
    // document: more than 256 distinct weights, which takes the wide codes.
    let runs: Vec<String> = (2..300).map(|k| "a".repeat(k)).collect();
    let small: Vec<&str> = names.to_vec();
    let large: Vec<&str> = names
        .iter()
        .copied()
        .chain(runs.iter().map(String::as_str))
        .collect();
    for (corpus, wide) in [(small, false), (large, true)] {
        postings_round_trip_on(&corpus, wide);
    }
}

fn postings_round_trip_on(corpus: &[&str], wide: bool) {
    for n in [2, 3] {
        let processed: Vec<String> = corpus
            .iter()
            .map(|s| TFIDFMatcher::text_into_ngrams(s, n))
            .collect();
        let fitted = Vectorizer::fit(&processed);
        let matrix = fitted.transform(&processed);
        let mut expected: Vec<Vec<(u32, u64)>> = vec![Vec::new(); matrix.cols()];
        for (doc, row) in matrix.outer_iterator().enumerate() {
            for (feature, &weight) in row.iter() {
                expected[feature].push((u32::try_from(doc).unwrap(), weight.to_bits()));
            }
        }
        let matcher = TFIDFMatcher::new(corpus.iter().copied(), n).unwrap();
        assert_eq!(matches!(matcher.postings.codes, Codes::Wide(_)), wide);
        for (feature, expected) in expected.iter().enumerate() {
            let list = matcher.postings.get(feature).unwrap();
            let decoded: Vec<(u32, u64)> = list
                .documents()
                .map(|(pos, doc)| (doc, list.values[list.codes.get(pos)].to_bits()))
                .collect();
            assert_eq!(&decoded, expected, "n={n} feature={feature}");
        }
        assert!(matcher.postings.get(matrix.cols()).is_none());
    }
}

/// The parallel `fit_transform` must equal `fit` followed by `transform`: same vocabulary ids, same
/// rows, same weights bit for bit.
#[test]
fn fit_transform_matches_fit_then_transform() {
    let corpus: Vec<String> = [
        "ivan petrov",
        "petrov ivan",
        "aaa aaa aaa",
        "anna maria anna",
        "mohammed al mohammed",
        "x",
        "",
        "Élodie ÇA",
        "ivan ivanovich ivanov",
    ]
    .iter()
    .map(ToString::to_string)
    .collect();
    for n in [2, 3] {
        let processed: Vec<String> = corpus
            .iter()
            .map(|s| TFIDFMatcher::text_into_ngrams(s, n))
            .collect();
        let fitted = Vectorizer::fit(&processed);
        let expected = fitted.transform(&processed);
        let (_, actual) = Vectorizer::fit_transform(&processed);
        assert_eq!(expected.shape(), actual.shape(), "n={n}");
        for (e, a) in expected.outer_iterator().zip(actual.outer_iterator()) {
            assert_eq!(e.indices(), a.indices(), "n={n}");
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(e.data()), bits(a.data()), "n={n}");
        }
    }
}

/// A matcher built with `from_shared` on another matcher's corpus must match exactly as one built
/// with `new` on the same strings, and share the corpus rather than copy it.
#[test]
fn from_shared_matches_new() {
    let corpus = [
        "ivan petrov",
        "petrov ivan",
        "anna maria",
        "mohammed al mohammed",
        "maria anna petrova",
    ];
    let bigrams = TFIDFMatcher::new(corpus, 2).unwrap();
    let shared = TFIDFMatcher::from_shared(bigrams.shared_haystack().clone(), 3).unwrap();
    let fresh = TFIDFMatcher::new(corpus, 3).unwrap();
    assert!(Arc::ptr_eq(
        bigrams.shared_haystack(),
        shared.shared_haystack()
    ));
    for needle in ["ivan petrov", "petrova maria", "mohamed", "zzz"] {
        let key = |matches: Vec<MatchEntry>| {
            matches
                .into_iter()
                .map(|m| {
                    (
                        m.haystack_idx,
                        m.haystack.to_owned(),
                        m.confidence.to_bits(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            key(shared.find(needle, 3).unwrap().matches),
            key(fresh.find(needle, 3).unwrap().matches),
            "{needle}"
        );
    }
}

/// Discarding the corpus leaves the matches as they were, but for their (now empty) strings.
#[test]
fn discard_haystack_keeps_matches() {
    let corpus = [
        "ivan petrov",
        "petrov ivan",
        "anna maria",
        "maria anna petrova",
    ];
    let mut matcher = TFIDFMatcher::new(corpus, 3).unwrap();
    let key = |matches: Vec<MatchEntry>| {
        matches
            .into_iter()
            .map(|m| (m.haystack_idx, m.confidence.to_bits()))
            .collect::<Vec<_>>()
    };
    let before = key(matcher.find("ivan petrov", 3).unwrap().matches);
    matcher.discard_haystack();
    let after = matcher.find("ivan petrov", 3).unwrap().matches;
    assert!(after.iter().all(|m| m.haystack.is_empty()));
    assert_eq!(key(after), before);
    assert_ne!(before, Vec::new());
}

/// A matcher written out and read back gives the same matches to the bit, in a format with a
/// bytes type and in one without.
#[cfg(feature = "serde")]
#[test]
fn a_matcher_read_back_matches_the_same() {
    let corpus: Vec<String> = (0..300)
        .map(|i| {
            format!(
                "ivan{} petrov{} anna maria {}",
                i % 7,
                i % 11,
                "na".repeat(i % 5)
            )
        })
        .collect();
    let key = |matcher: &TFIDFMatcher, needle: &str| {
        matcher
            .find(needle, 10)
            .unwrap()
            .matches
            .into_iter()
            .map(|m| {
                (
                    m.haystack_idx,
                    m.haystack.to_owned(),
                    m.confidence.to_bits(),
                )
            })
            .collect::<Vec<_>>()
    };
    for discard in [false, true] {
        let mut matcher = TFIDFMatcher::new(corpus.clone(), 3).unwrap();
        if discard {
            matcher.discard_haystack();
        }
        let packed = rmp_serde::to_vec(&matcher).unwrap();
        let from_bytes: TFIDFMatcher = rmp_serde::from_slice(&packed).unwrap();
        let from_reader: TFIDFMatcher = rmp_serde::from_read(&packed[..]).unwrap();
        let json = serde_json::to_string(&matcher).unwrap();
        let from_json: TFIDFMatcher = serde_json::from_str(&json).unwrap();
        for needle in ["ivan3 petrov", "maria anna", "nanana", "zzz"] {
            let expected = key(&matcher, needle);
            assert_eq!(key(&from_bytes, needle), expected, "{needle}");
            assert_eq!(key(&from_reader, needle), expected, "{needle}");
            assert_eq!(key(&from_json, needle), expected, "{needle}");
        }
        assert_ne!(key(&matcher, "ivan3 petrov"), Vec::new());
    }
    // A truncated array is refused, not read short.
    let matcher = TFIDFMatcher::new(corpus, 3).unwrap();
    let mut packed = rmp_serde::to_vec(&matcher).unwrap();
    packed.truncate(packed.len() - 3);
    assert!(rmp_serde::from_slice::<TFIDFMatcher>(&packed).is_err());
}

/// Of documents of the same similarity the earlier in the corpus come first, and are the ones
/// kept where `top_k` cuts through them — in a small corpus and in a large one alike.
#[test]
fn equal_similarities_go_by_the_order_of_the_corpus() {
    for filler in [0usize, SCAN_MAX_DOCS + BLOCK as usize] {
        // The same two words in either order: one n-gram vector, one similarity.
        let mut corpus: Vec<String> = Vec::new();
        for i in 0..filler {
            corpus.push(format!("zq{i} xw{}", i * 7));
            if i % 1000 == 0 {
                corpus.push("anna maria".into());
                corpus.push("maria anna".into());
            }
        }
        for _ in 0..5 {
            corpus.push("anna maria".into());
            corpus.push("maria anna".into());
        }
        let twins: Vec<usize> = corpus
            .iter()
            .enumerate()
            .filter(|(_, name)| name.contains("anna"))
            .map(|(i, _)| i)
            .collect();
        let matcher = TFIDFMatcher::new(corpus.iter().cloned(), 3).unwrap();
        for top_k in [1, 3, twins.len() - 1, twins.len()] {
            let found: Vec<usize> = matcher
                .find("maria anna", top_k)
                .unwrap()
                .matches
                .iter()
                .map(|m| m.haystack_idx)
                .collect();
            assert_eq!(found, twins[..top_k], "top_k={top_k}, {filler} others");
        }
    }
}

/// The selection with the ties is the best `top_k` and every document as similar as the last of
/// them, whatever the order the documents are offered in.
#[test]
fn the_selection_keeps_every_document_as_similar_as_the_last() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: usize| -> usize {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % n
    };
    for case in 0..2_000 {
        // Few distinct similarities, so that most are shared.
        let n = 1 + next(60);
        let levels = 1 + next(6);
        #[allow(clippy::cast_precision_loss)]
        let sims: Vec<f64> = (0..n).map(|_| next(levels) as f64 / 7.0).collect();
        let top_k = 1 + next(12);
        let at_most = if next(3) == 0 {
            top_k + next(5)
        } else {
            usize::MAX
        };
        // The expected: by similarity, then by index; cut after the last as similar as the
        // `top_k`-th, and at `at_most`.
        let mut ranked: Vec<usize> = (0..n).collect();
        ranked.sort_by(|&a, &b| sims[b].total_cmp(&sims[a]).then(a.cmp(&b)));
        let last = sims[ranked[top_k.min(n) - 1]];
        let with_ties: Vec<usize> = ranked
            .iter()
            .copied()
            .take_while(|&doc| sims[doc] >= last)
            .take(at_most.max(top_k))
            .collect();
        let best: Vec<usize> = ranked.iter().copied().take(top_k).collect();
        // Offered in an order of its own.
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, next(i + 1));
        }
        for (with_ties, expected) in [(None, &best), (Some(at_most), &with_ties)] {
            let mut top = Top::new(Limit { top_k, with_ties });
            for &doc in &order {
                top.offer(sims[doc], doc);
            }
            let kept: Vec<usize> = top.into_sorted().iter().map(|scored| scored.idx).collect();
            assert_eq!(
                &kept, expected,
                "case {case}: top_k={top_k} {with_ties:?} {sims:?}"
            );
        }
    }
}

/// A document as similar as the last of the `top_k` is returned with them.
#[test]
fn find_with_ties_returns_the_likes_of_the_last() {
    let corpus = [
        "anna maria",
        "boris ivanov",
        "maria anna",
        "ivan borisov",
        "anna",
    ];
    let matcher = TFIDFMatcher::new(corpus.iter().map(ToString::to_string), 3).unwrap();
    let found = |needle: &str, top_k: usize, at_most: usize| -> Vec<usize> {
        matcher
            .find_with_ties(needle, top_k, at_most)
            .unwrap()
            .matches
            .iter()
            .map(|m| m.haystack_idx)
            .collect()
    };
    // The two orders of the words are one similarity: both come where one is asked for.
    assert_eq!(found("maria anna", 1, usize::MAX), [0, 2]);
    assert_eq!(found("maria anna", 1, 1), [0]);
    assert_eq!(found("maria anna", 2, usize::MAX), [0, 2]);
    // Nothing is like the last of three.
    assert_eq!(found("maria anna", 3, usize::MAX), [0, 2, 4]);
    assert_eq!(
        matcher.find("maria anna", 1).unwrap().matches[0].haystack_idx,
        0
    );
}

/// A needle equal to a document has a similarity of exactly 1 to it — the n-grams of the needle
/// are weighted by the corpus's idf, as the document's are — however rare or common its n-grams.
#[test]
fn an_exact_copy_has_a_similarity_of_one() {
    let corpus: Vec<String> = (0..2_000)
        .map(|i| {
            format!(
                "{} {}ov {}",
                ["ivan", "petr", "anna", "maria", "oleg"][i % 5],
                ["kuzn", "smirn", "zhel", "ab", "x"][i % 7 % 5],
                "na".repeat(i % 3 + 1) + &i.to_string()
            )
        })
        .collect();
    // A small corpus (the scan) and one past `SCAN_MAX_DOCS` (the blocked scorer).
    let large: Vec<String> = (0..SCAN_MAX_DOCS + 100)
        .map(|i| corpus[i % corpus.len()].clone() + " " + &(i / corpus.len()).to_string())
        .collect();
    for corpus in [&corpus, &large] {
        let matcher = TFIDFMatcher::new(corpus.iter().map(String::as_str), 3).unwrap();
        for (idx, doc) in corpus.iter().enumerate().step_by(97) {
            let found = matcher.find(doc, 1).unwrap();
            assert_eq!(found.matches[0].haystack_idx, idx, "{doc}");
            assert_eq!(found.matches[0].confidence, 1.0, "{doc}");
            let (v, q_norm) = matcher.query_vector(doc);
            let dot: f64 = v
                .iter()
                .map(|(f, &q)| {
                    let list = matcher.postings.get(f).unwrap();
                    list.documents()
                        .find(|&(_, d)| d as usize == idx)
                        .map_or(0.0, |(pos, _)| q * list.values[list.codes.get(pos)])
                })
                .sum();
            let similarity = super::similarity(dot, q_norm, matcher.haystack_norm[idx]);
            assert!((similarity - 1.0).abs() < 1e-12, "{doc}: {similarity}");
        }
    }
}

/// `find_many` gives each needle what `find` gives it, whatever the other needles.
#[test]
fn find_many_is_find_for_each() {
    let corpus = [
        "Vladimir Putin",
        "Putin Vladimir",
        "Vladimir Vladimirovich Putin",
        "Joe Biden",
    ];
    let matcher = TFIDFMatcher::new(corpus, 3).unwrap();
    let key = |needle: &Needle| {
        needle
            .matches
            .iter()
            .map(|m| (m.haystack_idx, m.confidence.to_bits()))
            .collect::<Vec<_>>()
    };
    let alone = matcher.find("vladimr putn", 3).unwrap();
    for batch in [
        vec!["vladimr putn"],
        vec!["vladimir", "vladimr putn", "vladimir vladimirovich"],
    ] {
        let results = matcher.find_many(batch.clone(), 3).unwrap();
        let at = batch.iter().position(|&n| n == "vladimr putn").unwrap();
        assert_eq!(key(&results[at]), key(&alone));
        for (needle, result) in batch.iter().zip(&results) {
            assert_eq!(key(result), key(&matcher.find(needle, 3).unwrap()));
        }
    }
    // A batch large enough to be spread over the threads comes back in the order of the needles.
    let words = ["vladimir", "putn", "joe", "bidn", "vladimirovich", "zzz"];
    let batch: Vec<String> = (0..1000)
        .map(|i| format!("{} {}", words[i % words.len()], words[i * 7 % words.len()]))
        .collect();
    let results = matcher
        .find_many(batch.iter().map(String::as_str).collect::<Vec<_>>(), 3)
        .unwrap();
    assert_eq!(results.len(), batch.len());
    for (needle, result) in batch.iter().zip(&results) {
        assert_eq!(result.needle, needle);
        assert_eq!(key(result), key(&matcher.find(needle, 3).unwrap()));
    }
}

/// Punctuation, symbols and `_` separate words, as whitespace does; letters with their combining
/// marks and digits do not.
#[test]
fn punctuation_separates_words() {
    for n in [2, 3] {
        let words = TFIDFMatcher::text_into_ngrams("putin vladimir", n);
        for text in [
            "PUTIN, Vladimir",
            "putin.vladimir",
            "putin-vladimir",
            "(putin) _vladimir_!",
        ] {
            assert_eq!(TFIDFMatcher::text_into_ngrams(text, n), words, "{text}");
        }
    }
    assert_eq!(
        TFIDFMatcher::text_into_ngrams("o'brien", 3),
        "_o_ _br bri rie ien en_"
    );
    assert_eq!(TFIDFMatcher::text_into_ngrams("r2d2", 3), "_r2 r2d 2d2 d2_");
    // A decomposed letter is one word with its mark, as the composed one is.
    let mut prepared = String::new();
    split::Splitter {
        n: 3,
        splitting: Splitting::WithinWords,
    }
    .prepare("Jose\u{301} Marti\u{301}", &mut prepared);
    assert_eq!(prepared, "_jose\u{301}_marti\u{301}_");

    let matcher = TFIDFMatcher::new(["PUTIN, Vladimir Vladimirovich", "Joe Biden"], 3).unwrap();
    let found = matcher.find("Putin Vladimir Vladimirovich", 1).unwrap();
    assert_eq!(found.matches[0].haystack_idx, 0);
    assert_eq!(found.matches[0].confidence, 1.0);
}

/// With [`QueryWeighting::Count`] the idf weighs in on the document's side alone: the score is
/// the cosine of the query's counts and the document's tf-idf vector. A copy of a document is
/// still the first found, a little below 1; and the choice changes nothing in the index.
#[test]
fn a_query_weighted_by_its_counts() {
    let corpus = [
        "Vladimir Putin",
        "Vladimir Vladimirovich Putin",
        "Vladimir Zhirinovsky",
        "Joe Biden",
    ];
    let by_idf = TFIDFMatcher::new(corpus, 3).unwrap();
    assert_eq!(by_idf.query_weighting(), QueryWeighting::CorpusIdf);
    let by_count = by_idf.clone().with_query_weighting(QueryWeighting::Count);
    assert_eq!(by_count.query_weighting(), QueryWeighting::Count);

    let (v, q_norm) = by_count.query_vector("vladimir putin");
    assert!(
        v.iter()
            .all(|(_, &weight)| (weight - 1.0).abs() < f64::EPSILON)
    );
    assert!((q_norm * q_norm - f64::from(u32::try_from(v.nnz()).unwrap())).abs() < 1e-9);

    let found = by_count.find("Vladimir Putin", 4).unwrap();
    assert_eq!(found.matches[0].haystack_idx, 0);
    let copy = found.matches[0].confidence;
    assert!(copy < 1.0 && copy > 0.95, "{copy}");
    // The cosine, made by hand.
    let dot: f64 = v
        .iter()
        .map(|(feature, &q)| {
            let list = by_count.postings.get(feature).unwrap();
            list.documents()
                .find(|&(_, d)| d == 0)
                .map_or(0.0, |(pos, _)| q * list.values[list.codes.get(pos)])
        })
        .sum();
    // (A match's confidence is rounded to two decimals.)
    assert!((super::similarity(dot, q_norm, by_count.haystack_norm[0]) - copy).abs() <= 0.005);
    assert_eq!(
        by_idf.find("Vladimir Putin", 1).unwrap().matches[0].confidence,
        1.0
    );

    // `find_many` is `find` for each, with either weighting.
    let many = by_count.find_many(vec!["vladimr putn", "joe"], 2).unwrap();
    let alone = by_count.find("vladimr putn", 2).unwrap();
    assert_eq!(many[0].matches.len(), alone.matches.len());
    for (a, b) in many[0].matches.iter().zip(&alone.matches) {
        assert_eq!(
            (a.haystack_idx, a.confidence.to_bits()),
            (b.haystack_idx, b.confidence.to_bits())
        );
    }
}

/// The weighting of queries is saved with the matcher; an index saved before it was a choice
/// has none, and weights them by the corpus's idf.
#[cfg(feature = "serde")]
#[test]
fn the_query_weighting_is_saved() {
    let matcher = TFIDFMatcher::new(["Vladimir Putin", "Joe Biden"], 3)
        .unwrap()
        .with_query_weighting(QueryWeighting::Count);
    let packed = rmp_serde::to_vec(&matcher).unwrap();
    let back: TFIDFMatcher = rmp_serde::from_slice(&packed).unwrap();
    assert_eq!(back.query_weighting(), QueryWeighting::Count);

    let mut json: serde_json::Value = serde_json::to_value(&matcher).unwrap();
    assert!(
        json.as_object_mut()
            .unwrap()
            .remove("query_weighting")
            .is_some()
    );
    let old: TFIDFMatcher = serde_json::from_value(json).unwrap();
    assert_eq!(old.query_weighting(), QueryWeighting::CorpusIdf);
}

/// A matcher is ready to search once it is built, and once it is read back: the cell bounds of
/// a large corpus, which are not saved, are made at both.
#[cfg(feature = "serde")]
#[test]
fn the_cell_bounds_are_made_at_the_build_and_at_the_read() {
    // Sorted, so that the documents next to each other are alike and the bounds pay.
    let mut large: Vec<String> = (0..SCAN_MAX_DOCS + 5_000)
        .map(|i| {
            format!(
                "{}ov {} {}",
                ["kuzn", "smirn", "zhel", "petr", "sidor"][i % 5],
                ["ivan", "petr", "anna", "maria", "oleg", "igor", "olga"][i % 7],
                i / 35
            )
        })
        .collect();
    large.sort();
    let small = &large[..2_000];
    for (corpus, with_cells) in [(&large[..], true), (small, false)] {
        let matcher = TFIDFMatcher::new(corpus.iter().map(String::as_str), 3).unwrap();
        assert_eq!(matcher.cells.is_some(), with_cells);
        let packed = rmp_serde::to_vec(&matcher).unwrap();
        let back: TFIDFMatcher = rmp_serde::from_slice(&packed).unwrap();
        assert_eq!(back.cells.is_some(), with_cells);
        for needle in ["kuznov ivan 12", "smirnow ana 700", "zhelov"] {
            let key = |matcher: &TFIDFMatcher| {
                matcher
                    .find(needle, 30)
                    .unwrap()
                    .matches
                    .iter()
                    .map(|m| (m.haystack_idx, m.confidence.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(key(&matcher), key(&back));
        }
    }
}

/// A string has the same n-grams in whatever Unicode form it comes, so a copy of a document scores
/// 1 however it is encoded; and the case distinctions lowercasing leaves are folded.
#[test]
fn one_string_in_any_form_scores_one() {
    use unicode_normalization::UnicodeNormalization;
    let nfc_nfd = |s: &str| -> (String, String) { (s.nfc().collect(), s.nfd().collect()) };
    let mut pairs: Vec<(String, String)> = [
        "José Martí",
        "Müller",
        "Ёлкин Йошкин",
        "김정은",
        "Οδυσσέας",
        "Nguyễn Tấn Dũng",
    ]
    .iter()
    .map(|s| nfc_nfd(s))
    .collect();
    for (document, query) in [
        ("ﬁnn", "finn"),
        ("ＰＵＴＩＮ", "putin"),
        ("Straße", "STRASSE"),
        ("GROẞ", "gross"),
        ("Οδυσσευς", "ΟΔΥΣΣΕΥΣ"),
        ("x²", "x2"),
    ] {
        pairs.push((document.to_owned(), query.to_owned()));
    }
    for n in [2, 3] {
        for (document, query) in &pairs {
            let matcher = TFIDFMatcher::new([document.as_str(), "Joe Biden"], n).unwrap();
            assert_eq!(
                TFIDFMatcher::text_into_ngrams(document, n),
                TFIDFMatcher::text_into_ngrams(query, n),
                "{document:?} {query:?}"
            );
            let found = matcher.find(query, 1).unwrap();
            assert_eq!(found.matches[0].confidence, 1.0, "{document:?} {query:?}");
        }
    }
    // A spacing diaeresis is a space and a combining mark in NFKD: it separates words, and the
    // mark is not a word of its own.
    assert_eq!(TFIDFMatcher::text_into_ngrams("a¨b", 2), "_a a_ _b b_");
}

/// Normalizing is idempotent, character by character: a text already normalized has the same
/// n-grams as the text it was made of.
#[test]
fn normalizing_twice_is_normalizing_once() {
    for c in (0..=0x10_FFFF).filter_map(char::from_u32) {
        let once = TFIDFMatcher::normalize(c.encode_utf8(&mut [0; 4]));
        assert_eq!(
            TFIDFMatcher::normalize(&once),
            once,
            "{c:?} U+{:04X}",
            c as u32
        );
    }
}

/// Across words, the n-grams that run from one word into the next are made too: with bigrams
/// there are none, so the two splittings are the same.
#[test]
fn n_grams_across_words() {
    let across =
        |text: &str, n: usize| TFIDFMatcher::split_into_ngrams(text, n, Splitting::AcrossWords);
    assert_eq!(across("Lets get", 3), "_le let ets ts_ s_g _ge get et_");
    assert_eq!(
        across("PUTIN, Vladimir", 4),
        "_put puti utin tin_ in_v n_vl _vla vlad ladi adim dimi imir mir_"
    );
    for text in ["Lets get rusty", "PUTIN, Vladimir", "a b c"] {
        assert_eq!(across(text, 2), TFIDFMatcher::text_into_ngrams(text, 2));
    }
}

/// Within words the order of the words is not seen; across words a document with the query's
/// words in its order comes first, and a copy scores 1 either way.
#[test]
fn the_order_of_the_words_across_words() {
    let corpus = ["Ivanov Petr", "Petr Ivanov", "Joe Biden"];
    let within = TFIDFMatcher::new(corpus, 3).unwrap();
    assert_eq!(within.splitting(), Splitting::WithinWords);
    let across = TFIDFMatcher::builder(3)
        .splitting(Splitting::AcrossWords)
        .build(corpus)
        .unwrap();
    assert_eq!(across.splitting(), Splitting::AcrossWords);

    let tied = within.find("petr ivanov", 2).unwrap();
    assert_eq!(tied.matches[0].confidence, tied.matches[1].confidence);
    for (query, first) in [("petr ivanov", 1), ("IVANOV, Petr", 0)] {
        let found = across.find(query, 2).unwrap();
        assert_eq!(found.matches[0].haystack_idx, first, "{query}");
        assert_eq!(found.matches[0].confidence, 1.0, "{query}");
        assert!(found.matches[1].confidence < 1.0, "{query}");
    }
    let shared = TFIDFMatcher::builder(3)
        .splitting(Splitting::AcrossWords)
        .build_shared(Arc::clone(across.shared_haystack()))
        .unwrap();
    assert_eq!(
        shared.features("petr ivanov"),
        across.features("petr ivanov")
    );
}

/// The splitting is saved with the matcher, and a query read back is split as the corpus was.
#[cfg(feature = "serde")]
#[test]
fn the_splitting_is_saved() {
    let matcher = TFIDFMatcher::builder(3)
        .splitting(Splitting::AcrossWords)
        .build(["Ivanov Petr", "Petr Ivanov"])
        .unwrap();
    let back: TFIDFMatcher = rmp_serde::from_slice(&rmp_serde::to_vec(&matcher).unwrap()).unwrap();
    assert_eq!(back.splitting(), Splitting::AcrossWords);
    assert_eq!(
        back.find("ivanov petr", 1).unwrap().matches[0].haystack_idx,
        0
    );

    let mut json: serde_json::Value = serde_json::to_value(&matcher).unwrap();
    json.as_object_mut().unwrap().remove("splitting").unwrap();
    let old: TFIDFMatcher = serde_json::from_value(json).unwrap();
    assert_eq!(old.splitting(), Splitting::WithinWords);
}

/// The whole string, as `tfidf_matcher` splits it: no words, no marks at their edges, `,` `-` `.`
/// `/` removed, and the spaces in the n-grams.
#[test]
fn n_grams_of_the_whole_string() {
    let whole =
        |text: &str, n: usize| TFIDFMatcher::split_into_ngrams(text, n, Splitting::WholeString);
    assert_eq!(whole("Lets get", 3), "let ets ts␣ s␣g ␣ge get");
    assert_eq!(
        whole("PUTIN, Vladimir", 3),
        "put uti tin in␣ n␣v ␣vl vla lad adi dim imi mir"
    );
    assert_eq!(
        whole("Jean-Pierre", 4),
        "jean eanp anpi npie pier ierr erre"
    );
    assert_eq!(whole("O'Brien", 3), "o'b 'br bri rie ien");
    assert_eq!(whole("Li\tWei", 3), "li␣ i␣w ␣we wei");
    assert_eq!(whole("Li", 3), "");
    assert_eq!(whole("Li", 0), "");

    let corpus = ["Ivanov Petr", "Petr Ivanov", "Joe Biden"];
    let matcher = TFIDFMatcher::builder(3)
        .splitting(Splitting::WholeString)
        .build(corpus)
        .unwrap();
    assert_eq!(matcher.splitting(), Splitting::WholeString);
    let found = matcher.find("IVANOV, Petr", 2).unwrap();
    assert_eq!(found.matches[0].haystack_idx, 0);
    assert_eq!(found.matches[0].confidence, 1.0);
    assert!(found.matches[1].confidence < 1.0);
}

/// A matcher built without the corpus strings, from an iterator, is the one built with them —
/// past the first chunk too — and the builder's choices are the matcher's.
#[test]
fn a_matcher_built_without_the_strings() {
    let corpus: Vec<String> = (0..vectorizer::CHUNK + 1_000)
        .map(|i| {
            format!(
                "{} {} {}",
                ["kuznetsov", "smirnova", "zhelezny"][i % 3],
                ["ivan", "anna", "oleg", "olga", "petr"][i % 5],
                i / 15
            )
        })
        .collect();
    let with = TFIDFMatcher::new(corpus.iter().map(String::as_str), 3).unwrap();
    let without = TFIDFMatcher::builder(3)
        .keep_haystack(false)
        .build(corpus.iter().map(String::as_str))
        .unwrap();
    assert!(without.shared_haystack().is_empty());
    let shared = TFIDFMatcher::builder(3)
        .keep_haystack(false)
        .build_shared(Arc::clone(with.shared_haystack()))
        .unwrap();
    assert!(shared.shared_haystack().is_empty());
    for needle in ["kuznetsov ivan 12", "smirnowa ana 4400", "zhelezny"] {
        let key = |matcher: &TFIDFMatcher| {
            matcher
                .find(needle, 30)
                .unwrap()
                .matches
                .iter()
                .map(|m| (m.haystack_idx, m.confidence.to_bits()))
                .collect::<Vec<_>>()
        };
        assert_eq!(key(&with), key(&without), "{needle}");
        assert_eq!(key(&with), key(&shared), "{needle}");
        assert!(
            without
                .find(needle, 30)
                .unwrap()
                .matches
                .iter()
                .all(|m| m.haystack.is_empty())
        );
    }

    let counted = TFIDFMatcher::builder(2)
        .splitting(Splitting::WholeString)
        .query_weighting(QueryWeighting::Count)
        .build(["Joe Biden"])
        .unwrap();
    assert_eq!(counted.splitting(), Splitting::WholeString);
    assert_eq!(counted.query_weighting(), QueryWeighting::Count);
    assert_eq!(
        counted.find("joe biden", 1).unwrap().matches[0].haystack,
        "Joe Biden"
    );
}

/// A text without words has no n-grams, whatever their length: an empty query matches nothing,
/// an empty document is found by nothing.
#[test]
fn a_text_without_words_has_no_n_grams() {
    for n in 1..=4 {
        for text in ["", " ", "—, !"] {
            assert_eq!(
                TFIDFMatcher::text_into_ngrams(text, n),
                "",
                "{text:?} n={n}"
            );
        }
        let matcher = TFIDFMatcher::new(["", "Joe Biden", "..."], n).unwrap();
        assert!(matcher.find("", 3).unwrap().matches.is_empty());
        assert!(matcher.find("?", 3).unwrap().matches.is_empty());
    }
}

/// A matcher read back holds its arrays at their length, as a built one does: no spare capacity.
#[cfg(feature = "serde")]
#[test]
fn a_matcher_read_back_has_no_spare_capacity() {
    let corpus: Vec<String> = (0..50_000)
        .map(|i| format!("kuz{} ivan{} {}", i % 97, i % 13, i))
        .collect();
    let built = TFIDFMatcher::new(corpus.iter().map(String::as_str), 3).unwrap();
    let read: TFIDFMatcher = rmp_serde::from_slice(&rmp_serde::to_vec(&built).unwrap()).unwrap();
    for matcher in [&built, &read] {
        let p = &matcher.postings;
        let codes = match &p.codes {
            Codes::Narrow(v) => (v.len(), v.capacity()),
            Codes::Wide(v) => (v.len(), v.capacity()),
        };
        for (name, (len, capacity)) in [
            ("offsets", (p.offsets.len(), p.offsets.capacity())),
            ("docs", (p.docs.len(), p.docs.capacity())),
            (
                "chunk_offsets",
                (p.chunk_offsets.len(), p.chunk_offsets.capacity()),
            ),
            ("chunks", (p.chunks.len(), p.chunks.capacity())),
            ("codes", codes),
            (
                "value_offsets",
                (p.value_offsets.len(), p.value_offsets.capacity()),
            ),
            ("values", (p.values.len(), p.values.capacity())),
            (
                "norms",
                (
                    matcher.haystack_norm.len(),
                    matcher.haystack_norm.capacity(),
                ),
            ),
        ] {
            assert_eq!(len, capacity, "{name}");
        }
    }
}

/// The postings made on all cores are those made a posting at a time: over three chunks of
/// documents and several tasks of features, with features in some chunks only and in none, with
/// counts of 65,535 and over, and with codes of either width.
#[test]
fn postings_in_parallel_are_the_serial_ones() {
    let n_docs = (2usize << CHUNK_BITS) + 1234;
    let n_features = 3 * FEATURES_PER_TASK + 8;
    for many_weights in [false, true] {
        let mut state = 12345u64;
        let mut next = |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        };
        let rows: Vec<vectorizer::CountRow> = (0..n_docs)
            .map(|doc| {
                let mut row: Vec<u32> = Vec::new();
                // Features 0..150 anywhere, some of them twice or thrice in a document.
                for _ in 0..=next(6) {
                    let feature = u32::try_from(next(150)).unwrap();
                    row.extend(std::iter::repeat_n(feature, 1 + usize::from(next(5) == 0)));
                }
                // Feature 150 past the first chunk alone, the next ones in a document of 11.
                if doc >= 1 << CHUNK_BITS && doc % 3 == 0 {
                    row.push(150);
                }
                if doc % 11 == 0 {
                    row.push(151 + u32::try_from(doc % 40).unwrap());
                }
                // Counts at and over what a `u16` holds; with `many_weights`, over 256 of them.
                match doc {
                    5 => row.extend(std::iter::repeat_n(7, 65_535)),
                    70_000 => row.extend(std::iter::repeat_n(7, 70_000)),
                    70_001 => row.extend(std::iter::repeat_n(152, 65_536)),
                    _ => {}
                }
                if many_weights && doc < 400 {
                    row.extend(std::iter::repeat_n(3, 10 + doc % 300));
                }
                row.sort_unstable();
                row.into_boxed_slice()
            })
            .collect();
        let mut doc_freqs = vec![0usize; n_features];
        for row in &rows {
            for (id, _) in vectorizer::counts(row) {
                doc_freqs[id as usize] += 1;
            }
        }
        assert_eq!(
            doc_freqs[150..].iter().filter(|&&df| df == 0).count(),
            n_features - 191
        );
        let weight = |id: u32, count: u32| f64::from(count) * (1.0 + f64::from(id) * 0.01);
        let serial = Postings::from_rows_serial(&rows, &doc_freqs, weight);
        let parallel = Postings::from_rows(rows, &doc_freqs, weight);
        assert_eq!(
            matches!(serial.codes, Codes::Wide(_)),
            many_weights,
            "the width of the codes"
        );
        // Not `assert_eq`: it would print both, megabytes of them.
        #[allow(clippy::manual_assert_eq)]
        {
            assert!(parallel == serial);
        }
    }
}
