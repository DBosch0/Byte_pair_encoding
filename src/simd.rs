/// SIMD-accelerated routines for BPE hot paths.
///
/// Two functions are exported:
///   - `count_pairs`  — initial O(T) scan to tally all adjacent pairs
///   - `find_pair`    — scan a token slice for all positions of one specific pair
///
/// On x86-64 with AVX2 the SIMD paths are selected at runtime via
/// `is_x86_feature_detected!`. All other targets fall through to the scalar
/// fallbacks, which produce identical results.
use rustc_hash::FxHashMap as HashMap;

// ── helpers shared by AVX2 and scalar ────────────────────────────────────────

#[inline(always)]
pub fn pack(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline(always)]
pub fn unpack(key: u64) -> (u32, u32) {
    ((key >> 32) as u32, key as u32)
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Count every adjacent pair in `tokens` and accumulate into `counts`.
pub fn count_pairs(tokens: &[u32], counts: &mut HashMap<u64, i64>) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { count_pairs_avx2(tokens, counts) };
    }
    count_pairs_scalar(tokens, counts);
}

/// Append every index `i` where `tokens[i] == a && tokens[i+1] == b` into `out`.
/// The caller must `clear()` `out` before calling; this lets the backing storage
/// be reused across repeated calls without reallocation.
///
/// Note: for AVX2 the underlying kernel owns its own local Vec for register
/// efficiency, so `out` reuse only avoids a final allocation, not intermediate
/// ones. For the scalar path, `out`'s capacity is fully reused.
pub fn find_pair_into(tokens: &[u32], a: u32, b: u32, out: &mut Vec<usize>) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // The AVX2 kernel owns a local Vec so the compiler can keep .len/.ptr
        // in registers. We assign the result into `out`, which replaces its
        // backing allocation but avoids re-entering the allocator if the new
        // Vec happens to be the same size.
        *out = unsafe { find_pair_avx2(tokens, a, b) };
        return;
    }
    find_pair_scalar_into(tokens, a, b, out);
}

/// Convenience wrapper that allocates a fresh Vec. Prefer `find_pair_into` when
/// the caller can provide a pre-allocated buffer.
pub fn find_pair(tokens: &[u32], a: u32, b: u32) -> Vec<usize> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { find_pair_avx2(tokens, a, b) };
    }
    find_pair_scalar(tokens, a, b)
}

// ── Scalar implementations ────────────────────────────────────────────────────

pub fn count_pairs_scalar(tokens: &[u32], counts: &mut HashMap<u64, i64>) {
    for w in tokens.windows(2) {
        *counts.entry(pack(w[0], w[1])).or_insert(0) += 1;
    }
}

pub fn find_pair_scalar_into(tokens: &[u32], a: u32, b: u32, out: &mut Vec<usize>) {
    for (i, w) in tokens.windows(2).enumerate() {
        if w[0] == a && w[1] == b {
            out.push(i);
        }
    }
}

pub fn find_pair_scalar(tokens: &[u32], a: u32, b: u32) -> Vec<usize> {
    let mut out = Vec::new();
    find_pair_scalar_into(tokens, a, b, &mut out);
    out
}

// ── AVX2 implementation ───────────────────────────────────────────────────────

/// Process 8 × u32 tokens per cycle using 256-bit YMM registers.
///
/// Strategy for `count_pairs_avx2`:
///   Load lane A = tokens[i..i+8]
///   Load lane B = tokens[i+1..i+9]   (one-element shift)
///   Each (A[k], B[k]) is a pair key; hash into `counts`.
///   We cannot avoid the HashMap write per pair, but the load+shift
///   is vectorised, removing the branch and reducing iterations by 8×.
///
/// Strategy for `find_pair_avx2`:
///   Broadcast `a` and `b` into two YMM registers.
///   Compare lanes A == a_vec and B == b_vec, AND the masks, extract positions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_pairs_avx2(tokens: &[u32], counts: &mut HashMap<u64, i64>) {
    use std::arch::x86_64::*;

    let n = tokens.len();
    if n < 2 {
        return;
    }

    let ptr = tokens.as_ptr();

    // Process 8-element chunks; the last element of each chunk overlaps
    // with the first element of the next (to form complete pairs).
    let full_chunks = (n - 1) / 8;

    for c in 0..full_chunks {
        let base = c * 8;
        // Load 8 left elements and 8 right elements (shifted by 1).
        // Use an intermediate stack array to extract all 8 lanes at once —
        // _mm256_extract_epi32 requires a compile-time immediate so looping
        // over it is not possible; storing to a stack array is equivalent.
        let mut a_arr = [0u32; 8];
        let mut b_arr = [0u32; 8];
        unsafe {
            let va: __m256i = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
            let vb: __m256i = _mm256_loadu_si256(ptr.add(base + 1) as *const __m256i);
            _mm256_storeu_si256(a_arr.as_mut_ptr() as *mut __m256i, va);
            _mm256_storeu_si256(b_arr.as_mut_ptr() as *mut __m256i, vb);
        }

        for k in 0..8 {
            let key = pack(a_arr[k], b_arr[k]);
            *counts.entry(key).or_insert(0) += 1;
        }
    }

    // Scalar tail for the remainder.
    let scalar_start = full_chunks * 8;
    count_pairs_scalar(&tokens[scalar_start..], counts);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_pair_avx2(tokens: &[u32], a: u32, b: u32) -> Vec<usize> {
    use std::arch::x86_64::*;

    let n = tokens.len();
    if n < 2 {
        return vec![];
    }

    let mut positions = Vec::new();
    let ptr = tokens.as_ptr();

    let full_chunks = (n - 1) / 8;

    // Broadcast comparison targets into SIMD registers once outside the loop.
    let va_splat = _mm256_set1_epi32(a as i32);
    let vb_splat = _mm256_set1_epi32(b as i32);

    for c in 0..full_chunks {
        let base = c * 8;

        // movemask_epi8 collects the MSB of every byte lane (32 bits total for
        // a 256-bit register). Each u32 element spans 4 consecutive byte lanes,
        // so a matching u32 sets all 4 of its bits. We test bit 3 of each group
        // (the MSB of the most-significant byte) to detect a match.
        let bits = unsafe {
            let va: __m256i = _mm256_loadu_si256(ptr.add(base) as *const __m256i);
            let vb: __m256i = _mm256_loadu_si256(ptr.add(base + 1) as *const __m256i);
            let mask = _mm256_and_si256(
                _mm256_cmpeq_epi32(va, va_splat),
                _mm256_cmpeq_epi32(vb, vb_splat),
            );
            _mm256_movemask_epi8(mask) as u32
        };

        if bits != 0 {
            for k in 0..8usize {
                if (bits >> (k * 4 + 3)) & 1 == 1 {
                    positions.push(base + k);
                }
            }
        }
    }

    // Scalar tail.
    let scalar_start = full_chunks * 8;
    let tail = find_pair_scalar(&tokens[scalar_start..], a, b);
    positions.extend(tail.into_iter().map(|i| scalar_start + i));

    positions
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tokens(bytes: &[u32]) -> Vec<u32> {
        bytes.to_vec()
    }

    // Run both paths and assert they agree.
    fn assert_count_pairs_agree(tokens: &[u32]) {
        let mut scalar = HashMap::default();
        count_pairs_scalar(tokens, &mut scalar);

        let mut simd = HashMap::default();
        count_pairs(tokens, &mut simd);

        assert_eq!(scalar, simd, "count_pairs mismatch for {:?}", tokens);
    }

    fn assert_find_pair_agree(tokens: &[u32], a: u32, b: u32) {
        let scalar = find_pair_scalar(tokens, a, b);
        let simd = find_pair(tokens, a, b);
        assert_eq!(scalar, simd, "find_pair({},{}) mismatch for {:?}", a, b, tokens);
    }

    #[test]
    fn test_count_pairs_empty_and_single() {
        let mut c = HashMap::default();
        count_pairs(&[], &mut c);
        assert!(c.is_empty());
        count_pairs(&[42], &mut c);
        assert!(c.is_empty());
    }

    #[test]
    fn test_count_pairs_small() {
        for input in [
            vec![0u32, 1, 2, 3],
            vec![1, 1, 1, 1],
            vec![97, 98, 99, 97, 98, 99],
        ] {
            assert_count_pairs_agree(&input);
        }
    }

    #[test]
    fn test_count_pairs_larger_than_lane() {
        // Forces full AVX2 chunks + scalar tail.
        let tokens: Vec<u32> = (0..33).map(|i| i % 4).collect();
        assert_count_pairs_agree(&tokens);
    }

    #[test]
    fn test_count_pairs_all_bytes() {
        let tokens: Vec<u32> = (0u32..=255).cycle().take(512).collect();
        assert_count_pairs_agree(&tokens);
    }

    #[test]
    fn test_find_pair_basic() {
        let tokens = make_tokens(&[1, 2, 3, 1, 2, 4]);
        assert_find_pair_agree(&tokens, 1, 2);
        assert_find_pair_agree(&tokens, 2, 3);
        assert_find_pair_agree(&tokens, 5, 6);
    }

    #[test]
    fn test_find_pair_larger_than_lane() {
        let tokens: Vec<u32> = (0u32..100).map(|i| i % 3).collect();
        assert_find_pair_agree(&tokens, 0, 1);
        assert_find_pair_agree(&tokens, 1, 2);
        assert_find_pair_agree(&tokens, 2, 0);
    }

    #[test]
    fn test_find_pair_no_match() {
        let tokens = vec![0u32; 64];
        let result = find_pair(&tokens, 1, 2);
        assert!(result.is_empty());
    }

    #[test]
    fn test_find_pair_adjacent_identical() {
        // Tests the overlapping case: (a, a) in a run of a's.
        let tokens = vec![5u32; 20];
        assert_find_pair_agree(&tokens, 5, 5);
    }
}
