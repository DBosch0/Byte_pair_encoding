use std::collections::BinaryHeap;

use rustc_hash::{FxHashMap as HashMap, FxHashSet};

use crate::simd::{count_pairs, find_pair, pack, unpack};

const NONE: u32 = u32::MAX;

/// Trains BPE on a byte corpus using an arena-based doubly-linked list for O(1)
/// pair replacement and a lazy-deletion max-heap for O(log k) best-pair selection.
pub struct Trainer {
    tokens: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    active: Vec<bool>,
    pair_counts: HashMap<u64, i64>,
    pair_positions: HashMap<u64, FxHashSet<u32>>,
    heap: BinaryHeap<(i64, u64)>,
    pub next_token: u32,
    pub n_active: usize,
}

impl Trainer {
    /// Initialise with SIMD-accelerated pair counting (AVX2 if available, scalar fallback).
    pub fn new(corpus: &[u8]) -> Self {
        assert!(!corpus.is_empty(), "corpus must be non-empty");
        let tokens: Vec<u32> = corpus.iter().map(|&b| b as u32).collect();
        let mut pair_counts: HashMap<u64, i64> = HashMap::default();
        count_pairs(&tokens, &mut pair_counts);
        Self::from_tokens_and_counts(tokens, pair_counts)
    }

    /// Initialise using parallel SIMD pair counting (rayon + AVX2).
    pub fn new_parallel(corpus: &[u8]) -> Self {
        assert!(!corpus.is_empty(), "corpus must be non-empty");
        let tokens: Vec<u32> = corpus.iter().map(|&b| b as u32).collect();
        let pair_counts = crate::parallel::count_pairs_parallel(&tokens);
        Self::from_tokens_and_counts(tokens, pair_counts)
    }

    /// Build the full Trainer state from a token sequence and pre-computed pair counts.
    /// Constructs the doubly-linked list and position sets in one scalar pass, then
    /// seeds the lazy-deletion heap.
    fn from_tokens_and_counts(tokens: Vec<u32>, pair_counts: HashMap<u64, i64>) -> Self {
        let n = tokens.len();
        let prev: Vec<u32> = (0..n as u32)
            .map(|i| if i == 0 { NONE } else { i - 1 })
            .collect();
        let next: Vec<u32> = (0..n as u32)
            .map(|i| if i == n as u32 - 1 { NONE } else { i + 1 })
            .collect();

        let mut pair_positions: HashMap<u64, FxHashSet<u32>> = HashMap::default();
        for i in 0..n - 1 {
            let key = pack(tokens[i], tokens[i + 1]);
            pair_positions.entry(key).or_default().insert(i as u32);
        }

        let mut heap = BinaryHeap::with_capacity(pair_counts.len());
        for (&key, &count) in &pair_counts {
            heap.push((count, key));
        }

        Trainer {
            tokens,
            prev,
            next,
            active: vec![true; n],
            pair_counts,
            pair_positions,
            heap,
            next_token: 256,
            n_active: n,
        }
    }

    /// Decrement count for a pair; uses get_mut so it's a no-op if the pair
    /// was already removed (handles the case where the best pair equals a
    /// neighbor pair, e.g. merging (a, a) in a run of identical bytes).
    fn decrement_pair(&mut self, key: u64, pos: u32) {
        if let Some(positions) = self.pair_positions.get_mut(&key) {
            positions.remove(&pos);
            if positions.is_empty() {
                self.pair_positions.remove(&key);
            }
        }
        if let Some(count) = self.pair_counts.get_mut(&key) {
            *count -= 1;
            let new_count = *count;
            if new_count > 0 {
                self.heap.push((new_count, key));
            } else {
                self.pair_counts.remove(&key);
            }
        }
    }

    fn increment_pair(&mut self, key: u64, pos: u32) {
        self.pair_positions.entry(key).or_default().insert(pos);
        let count = self.pair_counts.entry(key).or_insert(0);
        *count += 1;
        self.heap.push((*count, key));
    }

    /// Learn up to `n_merges` BPE merge rules from the corpus and return them.
    pub fn train(&mut self, n_merges: usize) -> Vec<((u32, u32), u32)> {
        let mut merges = Vec::with_capacity(n_merges);

        'outer: for _ in 0..n_merges {
            let (_count, best_key) = loop {
                match self.heap.pop() {
                    None => break 'outer,
                    Some((count, key)) => {
                        let current = self.pair_counts.get(&key).copied().unwrap_or(0);
                        if count == current && current > 0 {
                            break (count, key);
                        }
                    }
                }
            };

            let (a, b) = unpack(best_key);
            let c = self.next_token;
            self.next_token += 1;

            let positions: Vec<u32> = self
                .pair_positions
                .remove(&best_key)
                .map(|s| s.into_iter().collect())
                .unwrap_or_default();
            self.pair_counts.remove(&best_key);

            for p in positions {
                if !self.active[p as usize] {
                    continue;
                }
                let q = self.next[p as usize];
                if q == NONE || !self.active[q as usize] {
                    continue;
                }
                // Pair_positions tracking must keep this current; if it drifts the
                // merge loop would silently skip valid positions without any signal.
                debug_assert!(
                    self.tokens[p as usize] == a && self.tokens[q as usize] == b,
                    "pair_positions tracking drift at p={p}: expected ({a},{b}), got ({},{})",
                    self.tokens[p as usize],
                    self.tokens[q as usize]
                );

                let s = self.prev[p as usize];
                let r = self.next[q as usize];

                // Remove the two pairs that will be broken by this merge.
                if s != NONE {
                    self.decrement_pair(pack(self.tokens[s as usize], a), s);
                }
                if r != NONE {
                    self.decrement_pair(pack(b, self.tokens[r as usize]), q);
                }

                // Merge: replace (a @ p, b @ q) with (c @ p), delete q.
                self.tokens[p as usize] = c;
                self.active[q as usize] = false;
                self.next[p as usize] = r;
                if r != NONE {
                    self.prev[r as usize] = p;
                }
                self.n_active -= 1;

                // Add the two new pairs introduced by c.
                if s != NONE {
                    self.increment_pair(pack(self.tokens[s as usize], c), s);
                }
                if r != NONE {
                    self.increment_pair(pack(c, self.tokens[r as usize]), p);
                }
            }

            merges.push(((a, b), c));
        }

        merges
    }

    /// Walk the live linked list and collect the current token sequence.
    pub fn collect_tokens(&self) -> Vec<u32> {
        let mut result = Vec::with_capacity(self.n_active);
        let mut cur: u32 = 0;
        loop {
            result.push(self.tokens[cur as usize]);
            cur = self.next[cur as usize];
            if cur == NONE {
                break;
            }
        }
        result
    }
}

/// Encodes new text using a learned set of merge rules and decodes tokens back
/// to bytes.
pub struct Encoder {
    merges: Vec<((u32, u32), u32)>,
    /// Maps every token (base byte 0..=255 + merged tokens) to its byte expansion.
    vocab: HashMap<u32, Vec<u8>>,
}

impl Encoder {
    pub fn from_merges(merges: &[((u32, u32), u32)]) -> Self {
        let mut vocab: HashMap<u32, Vec<u8>> = (0..256u32).map(|b| (b, vec![b as u8])).collect();

        for &((a, b), c) in merges {
            let combined_a = vocab
                .get(&a)
                .unwrap_or_else(|| panic!("token {a} not in vocab — merge list may be incomplete or out of order"))
                .clone();
            let combined_b = vocab
                .get(&b)
                .unwrap_or_else(|| panic!("token {b} not in vocab — merge list may be incomplete or out of order"))
                .clone();
            let mut combined = combined_a;
            combined.extend_from_slice(&combined_b);
            vocab.insert(c, combined);
        }

        Encoder {
            merges: merges.to_vec(),
            vocab,
        }
    }

    /// Apply merge rules in order using SIMD pair-find + in-place two-pointer compaction.
    /// O(T × M) time; SIMD find_pair scans each rule faster and the early-out on empty
    /// positions avoids the compaction pass for rules that don't match.
    pub fn encode(&self, text: &[u8]) -> Vec<u32> {
        let mut tokens: Vec<u32> = text.iter().map(|&b| b as u32).collect();

        for &((a, b), c) in &self.merges {
            if tokens.len() < 2 {
                break;
            }
            let positions = find_pair(&tokens, a, b);
            if positions.is_empty() {
                continue;
            }
            let mut write = 0usize;
            let mut read = 0usize;
            let mut pos_iter = positions.iter().peekable();
            while read < tokens.len() {
                // Skip stale positions consumed as the right element of a previous merge
                // (only possible when a == b, e.g. merging (x,x) in a run of x's).
                while pos_iter.peek().map(|&&p| p < read).unwrap_or(false) {
                    pos_iter.next();
                }
                if pos_iter.peek() == Some(&&read) {
                    pos_iter.next();
                    tokens[write] = c;
                    write += 1;
                    read += 2;
                } else {
                    tokens[write] = tokens[read];
                    write += 1;
                    read += 1;
                }
            }
            tokens.truncate(write);
        }

        tokens
    }

    pub fn decode(&self, tokens: &[u32]) -> Vec<u8> {
        let mut result = Vec::new();
        for &t in tokens {
            if let Some(bytes) = self.vocab.get(&t) {
                result.extend_from_slice(bytes);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_most_frequent_pair_merged_first() {
        // (a,a) appears twice, (a,b) once — expect (a,a) first
        let corpus = b"aaab";
        let mut trainer = Trainer::new(corpus);
        let merges = trainer.train(1);
        assert_eq!(merges.len(), 1);
        let ((ma, mb), _c) = merges[0];
        assert_eq!((ma, mb), (b'a' as u32, b'a' as u32));
    }

    #[test]
    fn test_vocab_grows_by_one_per_merge() {
        // "abcabcabc" has only 3 unique pairs and collapses to 1 token in 4 merges.
        let corpus = b"abcabcabc";
        let n = 4;
        let mut trainer = Trainer::new(corpus);
        let merges = trainer.train(n);
        assert_eq!(merges.len(), n);
        for (i, &(_, c)) in merges.iter().enumerate() {
            assert_eq!(c, 256 + i as u32);
        }
    }

    #[test]
    fn test_identical_run_collapses() {
        // aaaa: merge (a,a)->c then (c,c)->d, leaving one token
        let corpus = b"aaaa";
        let mut trainer = Trainer::new(corpus);
        let merges = trainer.train(2);
        assert_eq!(merges.len(), 2);
        assert_eq!(trainer.collect_tokens().len(), 1);
    }

    #[test]
    fn test_roundtrip_ascii() {
        let corpus = b"hello world hello world hello world";
        let mut trainer = Trainer::new(corpus);
        let merges = trainer.train(15);

        let encoder = Encoder::from_merges(&merges);
        let decoded = encoder.decode(&encoder.encode(corpus));
        assert_eq!(decoded.as_slice(), corpus.as_slice());
    }

    #[test]
    fn test_roundtrip_all_bytes() {
        let corpus: Vec<u8> = (0u8..=255).cycle().take(512).collect();
        let mut trainer = Trainer::new(&corpus);
        let merges = trainer.train(50);

        let encoder = Encoder::from_merges(&merges);
        assert_eq!(encoder.decode(&encoder.encode(&corpus)), corpus);
    }

    #[test]
    fn test_alternating_pattern() {
        // ababab... — only one pair type; merge it repeatedly
        let corpus: Vec<u8> = b"ab".iter().cycle().copied().take(100).collect();
        let mut trainer = Trainer::new(&corpus);
        let merges = trainer.train(3);
        assert_eq!(merges.len(), 3);

        let encoder = Encoder::from_merges(&merges);
        assert_eq!(encoder.decode(&encoder.encode(&corpus)), corpus);
    }

    #[test]
    fn test_single_byte_corpus() {
        let corpus = b"aaaaaaaaa";
        let mut trainer = Trainer::new(corpus);
        // log2(9) ≈ 3 merges before sequence is length 1
        let merges = trainer.train(10);
        assert!(merges.len() <= 10);
        // Roundtrip must hold regardless
        let encoder = Encoder::from_merges(&merges);
        assert_eq!(encoder.decode(&encoder.encode(corpus)), corpus.to_vec());
    }

    #[test]
    fn test_parallel_init_matches_sequential() {
        let corpus: Vec<u8> = b"the quick brown fox jumps over the lazy dog "
            .iter()
            .cycle()
            .copied()
            .take(10_000)
            .collect();
        let merges_seq = Trainer::new(&corpus).train(50);
        let merges_par = Trainer::new_parallel(&corpus).train(50);
        assert_eq!(merges_seq, merges_par);
    }
}
