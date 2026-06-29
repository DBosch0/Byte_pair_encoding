/// Parallel pair counting for the BPE initial scan and encode path.
///
/// Two strategies are exposed, chosen based on the current vocabulary size:
///
/// 1. **Atomic flat array** (`count_pairs_atomic`) — used when `vocab_size ≤ FLAT_VOCAB_LIMIT`.
///    Each thread writes directly to a shared `AtomicU32` array indexed by
///    `a * vocab_size + b`.  No locks, no merging step.  Fits in L2/L3 when
///    vocab is small (e.g. 512² × 4 bytes = 1 MB).
///
/// 2. **Thread-local HashMaps** (`count_pairs_parallel`) — used for larger vocabs.
///    Each rayon thread runs the SIMD count_pairs kernel on its chunk, then the
///    results are merged via rayon's `reduce`.  Cross-chunk boundary pairs are
///    accounted for separately.
///
/// The parallel encode function is trivially data-parallel: chunks of the input
/// token slice are encoded independently by worker threads, then concatenated.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::simd::{count_pairs, find_pair, pack};

/// Vocabulary sizes at or below this threshold use the atomic flat-array path.
const FLAT_VOCAB_LIMIT: u32 = 512;

/// Chunk size for rayon workers (in tokens).  64 K tokens ≈ 256 KB at u32,
/// comfortably fits in L2 cache.
const CHUNK_SIZE: usize = 65_536;

// ── Public API ────────────────────────────────────────────────────────────────

/// Count all adjacent pairs in `tokens` in parallel.
///
/// `vocab_size` is the current number of distinct tokens (initially 256).
/// When it is ≤ `FLAT_VOCAB_LIMIT` the atomic flat-array strategy is used;
/// otherwise thread-local HashMaps are merged.
pub fn count_pairs_parallel(tokens: &[u32], vocab_size: u32) -> HashMap<u64, i64> {
    if vocab_size <= FLAT_VOCAB_LIMIT {
        count_pairs_atomic(tokens, vocab_size)
    } else {
        count_pairs_hashmaps(tokens)
    }
}

/// Encode `text` bytes into BPE tokens in parallel.
///
/// The merge rules are applied independently to equal-sized chunks of the
/// token stream; the only restriction is that chunks must begin and end on
/// independent token boundaries (which is always true here because BPE
/// encoding is a greedy left-to-right scan with no global state).
pub fn encode_parallel(text: &[u8], merges: &[((u32, u32), u32)]) -> Vec<u32> {
    if text.len() < CHUNK_SIZE {
        // Not worth the overhead for small inputs.
        return encode_chunk(text, merges);
    }

    text.par_chunks(CHUNK_SIZE)
        .flat_map(|chunk| encode_chunk(chunk, merges))
        .collect()
}

// ── Atomic flat-array strategy ────────────────────────────────────────────────

fn count_pairs_atomic(tokens: &[u32], vocab_size: u32) -> HashMap<u64, i64> {
    let vs = vocab_size as usize;
    let flat: Vec<AtomicU32> = (0..vs * vs).map(|_| AtomicU32::new(0)).collect();

    // Split into chunks and count cross-boundary pairs between adjacent chunks.
    let chunk_boundaries: Vec<usize> = (0..tokens.len()).step_by(CHUNK_SIZE).collect();

    // Process each chunk in parallel.
    chunk_boundaries.par_iter().for_each(|&start| {
        let end = (start + CHUNK_SIZE).min(tokens.len());
        let chunk = &tokens[start..end];
        for w in chunk.windows(2) {
            let a = w[0] as usize;
            let b = w[1] as usize;
            if a < vs && b < vs {
                flat[a * vs + b].fetch_add(1, Ordering::Relaxed);
            }
        }
        // The pair straddling the boundary between this chunk and the next
        // is not captured by windows(2) on the chunk alone.
        if end < tokens.len() {
            let a = tokens[end - 1] as usize;
            let b = tokens[end] as usize;
            if a < vs && b < vs {
                flat[a * vs + b].fetch_add(1, Ordering::Relaxed);
            }
        }
    });

    // Harvest non-zero entries into a HashMap.
    flat.into_iter()
        .enumerate()
        .filter_map(|(idx, cell)| {
            let count = cell.into_inner();
            if count > 0 {
                let a = (idx / vs) as u32;
                let b = (idx % vs) as u32;
                Some((pack(a, b), count as i64))
            } else {
                None
            }
        })
        .collect()
}

// ── Thread-local HashMap strategy ────────────────────────────────────────────

fn count_pairs_hashmaps(tokens: &[u32]) -> HashMap<u64, i64> {
    if tokens.len() < 2 {
        return HashMap::new();
    }

    // Build per-chunk local maps; include the cross-boundary pair at the end
    // of each chunk so no pair is missed.
    let n_chunks = tokens.len().div_ceil(CHUNK_SIZE);

    (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let start = c * CHUNK_SIZE;
            let end = (start + CHUNK_SIZE).min(tokens.len());
            let chunk = &tokens[start..end];

            let mut local: HashMap<u64, i64> = HashMap::new();
            count_pairs(chunk, &mut local);

            // Add the single pair that straddles the boundary to the next chunk.
            if end < tokens.len() {
                let key = pack(tokens[end - 1], tokens[end]);
                *local.entry(key).or_insert(0) += 1;
            }

            local
        })
        .reduce(HashMap::new, merge_maps)
}

fn merge_maps(mut a: HashMap<u64, i64>, b: HashMap<u64, i64>) -> HashMap<u64, i64> {
    for (key, count) in b {
        *a.entry(key).or_insert(0) += count;
    }
    a
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn encode_chunk(text: &[u8], merges: &[((u32, u32), u32)]) -> Vec<u32> {
    let mut tokens: Vec<u32> = text.iter().map(|&b| b as u32).collect();

    for &((a, b), c) in merges {
        if tokens.len() < 2 {
            break;
        }
        // Use SIMD find_pair to locate matches, then compact in-place.
        let positions = find_pair(&tokens, a, b);
        if positions.is_empty() {
            continue;
        }
        // Two-pointer compaction — positions are sorted ascending by find_pair.
        let mut write = 0usize;
        let mut read = 0usize;
        let mut pos_iter = positions.iter().peekable();
        while read < tokens.len() {
            // Skip positions that became stale because a previous merge
            // consumed them as the right element (only possible when a == b).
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

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::count_pairs_scalar;

    fn sequential_counts(tokens: &[u32]) -> HashMap<u64, i64> {
        let mut m = HashMap::new();
        count_pairs_scalar(tokens, &mut m);
        m
    }

    #[test]
    fn test_parallel_matches_sequential_small_vocab() {
        let tokens: Vec<u32> = (0u32..256).cycle().take(10_000).collect();
        let seq = sequential_counts(&tokens);
        let par = count_pairs_parallel(&tokens, 256);
        assert_eq!(seq, par);
    }

    #[test]
    fn test_parallel_matches_sequential_large_vocab() {
        // vocab_size > FLAT_VOCAB_LIMIT → exercises the HashMap path
        let tokens: Vec<u32> = (0u32..600).cycle().take(10_000).collect();
        let seq = sequential_counts(&tokens);
        let par = count_pairs_parallel(&tokens, 600);
        assert_eq!(seq, par);
    }

    #[test]
    fn test_parallel_spans_multiple_chunks() {
        // Force more than one rayon chunk.
        let tokens: Vec<u32> = (0u32..4).cycle().take(CHUNK_SIZE * 3 + 17).collect();
        let seq = sequential_counts(&tokens);
        let par = count_pairs_parallel(&tokens, 256);
        assert_eq!(seq, par);
    }

    #[test]
    fn test_encode_parallel_roundtrip() {
        use crate::bpe::{Encoder, Trainer};
        let corpus: Vec<u8> = b"hello world ".iter().cycle().copied().take(4096).collect();
        let mut trainer = Trainer::new(&corpus);
        let merges = trainer.train(20);

        let seq_encoded = Encoder::from_merges(&merges).encode(&corpus);
        let par_encoded = encode_parallel(&corpus, &merges);
        assert_eq!(seq_encoded, par_encoded);
    }

    #[test]
    fn test_encode_parallel_large() {
        use crate::bpe::{Encoder, Trainer};
        let corpus: Vec<u8> = (0u8..=255).cycle().take(CHUNK_SIZE * 2 + 100).collect();
        let mut trainer = Trainer::new(&corpus);
        let merges = trainer.train(30);

        let seq = Encoder::from_merges(&merges).encode(&corpus);
        let par = encode_parallel(&corpus, &merges);
        assert_eq!(seq, par);
    }
}
