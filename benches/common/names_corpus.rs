//! The synthetic corpus of names and the queries of the benchmarks `names` and `block_sizes`.

#![allow(dead_code)]

/// A small deterministic generator, so the corpus is the same on every run.
pub struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }

    /// An index below `n`, the low ones far likelier: a few names are borne by very many.
    fn skewed(&mut self, n: usize) -> usize {
        let (a, b) = (self.next(n), self.next(n));
        a.min(b) * a.min(b) / n
    }
}

const ONSETS: &[&str] = &[
    "b", "v", "g", "d", "zh", "z", "k", "l", "m", "n", "p", "r", "s", "t", "f", "kh", "ch", "sh",
    "al", "ab", "an", "ar", "el", "il", "ol", "st", "kr", "tr", "gr", "vl", "dm", "br",
];
const NUCLEI: &[&str] = &[
    "a", "e", "i", "o", "u", "y", "ya", "yu", "ei", "ai", "ou", "ia",
];
const SURNAME_ENDINGS: &[&str] = &[
    "ov", "ev", "in", "ova", "eva", "ina", "sky", "skaya", "enko", "uk", "yan", "ian", "idze",
    "shvili", "ovic", "ic", "ez", "es", "son", "sen", "er", "man", "i", "a", "o", "",
];

fn stem(rng: &mut Lcg, syllables: usize) -> String {
    (0..syllables)
        .map(|_| {
            format!(
                "{}{}",
                ONSETS[rng.next(ONSETS.len())],
                NUCLEI[rng.next(NUCLEI.len())]
            )
        })
        .collect()
}

fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// Names as sanctions and PEP lists write them: `SURNAME, Given Patronymic`, `Given SURNAME`,
/// `Given Second SURNAME` — sorted, as an index would hold its distinct names.
pub fn synthetic_corpus(n_docs: usize) -> Vec<String> {
    let mut rng = Lcg(0x2545_f491_4f6c_dd1d);
    let given: Vec<String> = (0..3_000)
        .map(|_| {
            let syllables = 1 + rng.next(3);
            let ending = ["", "", "n", "r", "l", "s", "d", "m", "k", "y"][rng.next(10)];
            capitalized(&format!("{}{ending}", stem(&mut rng, syllables)))
        })
        .collect();
    let surnames: Vec<String> = (0..120_000)
        .map(|_| {
            let syllables = 1 + rng.next(3);
            let ending = SURNAME_ENDINGS[rng.skewed(SURNAME_ENDINGS.len())];
            format!("{}{ending}", stem(&mut rng, syllables)).to_uppercase()
        })
        .collect();
    let mut corpus: Vec<String> = (0..n_docs)
        .map(|_| {
            let first = &given[rng.skewed(given.len())];
            let surname = &surnames[rng.skewed(surnames.len())];
            match rng.next(10) {
                0..=2 => {
                    let father = &given[rng.skewed(given.len())];
                    let ending = ["ovich", "evich", "ovna", "evna"][rng.next(4)];
                    format!("{surname}, {first} {father}{ending}")
                }
                3..=5 => format!("{first} {surname}"),
                6..=7 => format!("{first} {} {surname}", given[rng.skewed(given.len())]),
                8 => format!("{surname} {first}"),
                _ => format!("{first} {surname} {}", surnames[rng.skewed(surnames.len())]),
            }
        })
        .collect();
    corpus.sort_unstable();
    corpus.dedup();
    corpus
}

/// `(hit, miss)`: names of the corpus with a letter changed, and names put together from
/// the words of two of its names, which the corpus (most likely) does not hold.
pub fn queries_from(corpus: &[String], n: usize) -> (Vec<String>, Vec<String>) {
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let hit = (0..n)
        .map(|_| {
            let mut chars: Vec<char> = corpus[rng.next(corpus.len())].chars().collect();
            let letters: Vec<usize> = (0..chars.len())
                .filter(|&i| chars[i].is_alphabetic())
                .collect();
            if let Some(&at) = letters.get(rng.next(letters.len().max(1))) {
                chars[at] = if chars[at] == 'e' { 'a' } else { 'e' };
            }
            chars.into_iter().collect()
        })
        .collect();
    let miss = (0..n)
        .map(|_| {
            let (a, b) = (
                &corpus[rng.next(corpus.len())],
                &corpus[rng.next(corpus.len())],
            );
            let head = a.split_whitespace().next().unwrap_or("");
            let tail = b.split_whitespace().last().unwrap_or("");
            format!("{head} {tail}")
        })
        .collect();
    (hit, miss)
}

pub fn lines_of(path: &str) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("{path}: {err}"))
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::to_owned)
        .collect()
}
