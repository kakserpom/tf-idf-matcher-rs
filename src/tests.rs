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
        for n in [2, 3] {
            let matcher = TFIDFMatcher::new(corpus.iter().cloned(), n).unwrap();
            assert!(matcher.positive_weights);
            // With the cell bounds whatever their share of the postings, and without them.
            let cells = with_cells
                .then(|| super::Cells::build_within(&matcher.postings, &matcher.haystack_norm, 1.0))
                .flatten();
            assert_eq!(cells.is_some(), with_cells);
            matcher.cells.set(cells).unwrap();
            for q in 0..300 {
                let needle = if q % 3 == 0 {
                    corpus[next(corpus.len())].clone()
                } else {
                    (0..=next(3))
                        .map(|_| word(&mut next))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let ngrams = TFIDFMatcher::text_into_ngrams(&needle, n);
                let tfidf = matcher.fitted.transform([ngrams.as_str()]);
                let v = tfidf.outer_view(0).unwrap();
                let q_norm = tfidf.normalize()[0];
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
        let fitted = vectorizer::Vectorizer::fit(&processed);
        let matrix = fitted.transform(&processed);
        let mut expected: Vec<Vec<(u32, u64)>> = vec![Vec::new(); matrix.cols()];
        for (doc, row) in matrix.outer_iterator().enumerate() {
            for (feature, &weight) in row.iter() {
                expected[feature].push((u32::try_from(doc).unwrap(), weight.to_bits()));
            }
        }
        let matcher = TFIDFMatcher::new(corpus.iter().copied(), n).unwrap();
        assert_eq!(
            matches!(matcher.postings.codes, super::Codes::Wide(_)),
            wide
        );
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
    .map(std::string::ToString::to_string)
    .collect();
    for n in [2, 3] {
        let processed: Vec<String> = corpus
            .iter()
            .map(|s| TFIDFMatcher::text_into_ngrams(s, n))
            .collect();
        let fitted = vectorizer::Vectorizer::fit(&processed);
        let expected = fitted.transform(&processed);
        let (_, actual) = vectorizer::Vectorizer::fit_transform(&processed);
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
    assert!(std::sync::Arc::ptr_eq(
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
    for filler in [0usize, super::SCAN_MAX_DOCS + super::BLOCK as usize] {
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
        matcher.prepare();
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
            let mut top = super::Top::new(super::Limit { top_k, with_ties });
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
