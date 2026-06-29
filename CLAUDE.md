# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A Rust implementation of Byte Pair Encoding (BPE) — raw UTF-8 bytes (0..=255) as the initial vocabulary, trained to produce N merge rules that compress a corpus. Built in three progressive stages: single-threaded baseline → SIMD (AVX2) → parallel SIMD. Rust 2024 edition.

## Commands

```bash
cargo build                                       # compile
cargo test                                        # run all 21 tests
cargo test <name>                                 # run a single test by name substring
cargo bench                                       # run all criterion benchmarks
cargo bench -- <filter>                           # run one benchmark group, e.g. "encode"
cargo run --release -- <file> <n_merges>          # train BPE on a file
cargo run --release -- <file> <n_merges> --verbose           # print merge rules
cargo run --release -- <file> <n_merges> --parallel          # parallel SIMD init
cargo run --release -- <file> <n_merges> --parallel-encode   # parallel+SIMD encode
cargo clippy
cargo fmt
```

## Module structure

```
src/
  lib.rs        re-exports pub mod bpe, parallel, simd
  main.rs       thin CLI wrapper; imports via `use byte_pair_encoding::{bpe, parallel}`
  bpe.rs        Trainer + Encoder (core algorithm)
  simd.rs       AVX2 pair-count and pair-find; scalar fallbacks
  parallel.rs   rayon-based parallel pair-count + parallel encode
benches/
  bpe_bench.rs  criterion benchmarks: pair_count, find_pair, train, encode
```

## Architecture

### `bpe::Trainer`

Training uses an **arena-based doubly-linked list** over the token sequence (three parallel `Vec<u32>`: `tokens`, `prev`, `next`; deleted nodes are marked in a `Vec<bool>`) so each pair replacement is O(1) without reallocation.

Pair tracking is **incremental**: `pair_counts: HashMap<u64, i64>` and `pair_positions: HashMap<u64, FxHashSet<u32>>` are updated only for the pairs adjacent to each merge site, not recomputed from scratch. `FxHashSet` gives O(1) insert/remove vs O(log n) for `BTreeSet`, which matters for the merge loop where `decrement_pair`/`increment_pair` are called ~4× per position merged. Pairs are stored as `u64 = (a << 32) | b` via `simd::pack` / `simd::unpack`.

Best-pair selection uses a **lazy-deletion max-heap** (`BinaryHeap<(i64, u64)>`): stale entries (whose count no longer matches `pair_counts`) are discarded on pop.

Initialisation has two paths:
- `Trainer::new(corpus)` — SIMD pair count (`simd::count_pairs`) + scalar position scan
- `Trainer::new_parallel(corpus)` — parallel SIMD count (`parallel::count_pairs_parallel`) + scalar position scan

The merge loop itself is sequential (each merge depends on the previous result).

### `bpe::Encoder`

Applies learned merge rules using **SIMD `find_pair` + in-place two-pointer compaction** (O(T × M)). Each rule first locates all match positions via the AVX2 path, skips rules with no matches, then compacts in a single pass. Decodes via a `HashMap<u32, Vec<u8>>` vocab built from the merge list.

### `simd` module

- `count_pairs` — dispatches to AVX2 or scalar at runtime via `is_x86_feature_detected!`. Loads 8 × u32 tokens per iteration; stores to a stack array to extract lanes (avoids the compile-time-immediate restriction of `_mm256_extract_epi32`).
- `find_pair` — broadcasts target pair into two YMM registers, compares, extracts a bitmask via `_mm256_movemask_epi8`, tests bit 3 of each 4-bit group. Used by `parallel::encode_chunk` for the encoding hot path.

AVX2 functions are annotated `#[target_feature(enable = "avx2")]` so the rest of the binary doesn't require `-C target-cpu=native`.

### `parallel` module

**Pair counting** (`count_pairs_parallel`) always uses **thread-local FxHashMaps** via `rayon::par_iter` + `reduce(merge_maps)`. Each chunk runs the SIMD `count_pairs` kernel locally and adds its cross-boundary pair. An atomic flat-array alternative (`count_pairs_atomic`) is retained as `pub` for benchmark comparison; it was measured at ~15× slower than the hashmap path at all vocab sizes because it uses scalar `windows(2)` and `AtomicU32::fetch_add` contention instead of SIMD.

**Parallel encode** (`encode_parallel`) uses `par_chunks(65536)` over the byte input. Each chunk applies all merge rules independently via `find_pair` + stale-position-skipping compaction. Pairs that straddle chunk boundaries are not merged (minor sub-optimality for the encode path only).

## Key invariants

- Token 0..=255 are raw bytes; new tokens start at 256 and increment by 1 per merge.
- `simd::pack(a, b) = (a as u64) << 32 | b as u64` — used as the universal pair key across all three modules.
- Node 0 in the linked list is never deleted (it's always the leftmost token); traversal with `collect_tokens()` starts from index 0.
- The lazy heap may contain multiple entries for the same pair key; the current count is authoritative.

## Benchmark results (AVX2, release build)

| Benchmark | Baseline | Current | Speedup |
|---|---|---|---|
| `pair_count` (1M-token, parallel SIMD) | 6.4 ms scalar | 330 µs | ~19× |
| `find_pair` (1M tokens, single pair) | 241 µs scalar | 151 µs (AVX2) | 1.6× |
| `encode` sequential (100 merges, 1MB) | 38 ms | 9.8 ms (SIMD find_pair) | ~4× |
| `encode` parallel+SIMD (100 merges, 1MB) | — | 3.7 ms | — |
| `train` (200KB, 500 merges) | ~125 ms | ~83 ms | ~1.5× |
| `Trainer::new` (200KB init) | — | 2.9 ms | — |
