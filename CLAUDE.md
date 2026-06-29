# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A Rust implementation of Byte Pair Encoding (BPE) — raw UTF-8 bytes (0..=255) as the initial vocabulary, trained to produce N merge rules that compress a corpus. Built in three progressive stages: single-threaded baseline → SIMD (AVX2) → parallel SIMD. Rust 2024 edition.

## Commands

```bash
cargo build                                       # compile
cargo test                                        # run all 22 tests
cargo test <name>                                 # run a single test by name substring
cargo bench                                       # run all criterion benchmarks
cargo bench -- <filter>                           # run one benchmark group, e.g. "encode"
cargo run --release -- <file> <n_merges>          # train BPE on a file
cargo run --release -- <file> <n_merges> --verbose           # print merge rules
cargo run --release -- <file> <n_merges> --parallel          # parallel SIMD init
cargo run --release -- <file> <n_merges> --parallel-encode   # parallel+SIMD encode
cargo run --release --features mmap -- <file> <n_merges>     # memory-map corpus (zero-copy read)
cargo clippy
cargo fmt
```

## Features

- `mmap` — memory-maps the corpus file instead of copying it into a `Vec<u8>` via `fs::read`. Useful for large (multi-GB) corpora where avoiding the initial copy matters. Enable with `--features mmap`.

## Module structure

```
src/
  lib.rs        re-exports pub mod bpe, parallel, simd
  main.rs       thin CLI wrapper; Corpus enum hides mmap/owned distinction
  bpe.rs        Trainer + Encoder (core algorithm)
  simd.rs       AVX2 pair-count and pair-find; scalar fallbacks
  parallel.rs   rayon-based parallel pair-count + parallel encode
benches/
  bpe_bench.rs  criterion benchmarks: pair_count, find_pair, train, encode,
                pos_scan (BTreeSet vs FxHashSet), init_only (Trainer::new isolation)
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

Applies learned merge rules using **SIMD `find_pair` + in-place two-pointer compaction** (O(T × M)). Each rule first locates all match positions via the AVX2 path, skips rules with no matches via an `is_empty()` early-out, then compacts in a single pass. Decodes via a `HashMap<u32, Vec<u8>>` vocab built from the merge list.

### `simd` module

- `count_pairs` — dispatches to AVX2 or scalar at runtime via `is_x86_feature_detected!`. Loads 8 × u32 tokens per iteration; stores to a stack array to extract lanes (avoids the compile-time-immediate restriction of `_mm256_extract_epi32`).
- `find_pair` — broadcasts target pair into two YMM registers, compares, extracts a bitmask via `_mm256_movemask_epi8`, tests bit 3 of each 4-bit group. The AVX2 kernel owns a local `Vec` so the compiler can keep `.len`/`.ptr` in registers across the push loop. Used by `Encoder::encode` and `parallel::encode_chunk` for the encoding hot path.
- `find_pair_into` — public API that appends into a caller-provided `&mut Vec<usize>`. For the AVX2 path, the kernel still runs with a local Vec (assigned into `out` at the end) to avoid the register-pressure penalty of writing through a reference in the hot loop. For the scalar path, `out`'s capacity is fully reused. Benchmarked: routing the encode hot path through `find_pair_into` produced a 29% regression on x86-64 AVX2, so hot paths call `find_pair` directly.
- `find_pair_scalar_into` — scalar equivalent that pushes directly into `out`; useful when the caller controls the buffer and AVX2 is not available.

AVX2 functions are annotated `#[target_feature(enable = "avx2")]` so the rest of the binary doesn't require `-C target-cpu=native`.

### `parallel` module

**Pair counting** (`count_pairs_parallel`) always uses **thread-local FxHashMaps** via `rayon::par_iter` + `reduce(merge_maps)`. Each chunk runs the SIMD `count_pairs` kernel locally and adds its cross-boundary pair. An atomic flat-array alternative (`count_pairs_atomic`) is retained as `pub` for benchmark comparison; it was measured at ~15× slower than the hashmap path at all vocab sizes because it uses scalar `windows(2)` and `AtomicU32::fetch_add` contention instead of SIMD.

**Parallel encode** (`encode_parallel`) uses `par_chunks(65536)` over the byte input. Each chunk applies all merge rules independently via `find_pair` + stale-position-skipping compaction. Pairs that straddle chunk boundaries are not merged (minor sub-optimality for the encode path only).

### `main.rs`

The `Corpus` enum wraps either `Vec<u8>` (default) or `memmap2::Mmap` (with `--features mmap`) and implements `Deref<Target=[u8]>`. Exactly one variant is compiled per feature state, so there is no runtime overhead and no dead-code warnings in either configuration.

## Key invariants

- Token 0..=255 are raw bytes; new tokens start at 256 and increment by 1 per merge.
- `simd::pack(a, b) = (a as u64) << 32 | b as u64` — used as the universal pair key across all three modules.
- Node 0 in the linked list is never deleted (it's always the leftmost token); traversal with `collect_tokens()` starts from index 0.
- The lazy heap may contain multiple entries for the same pair key; the current count is authoritative.

## Benchmark results (AVX2, release build)

| Benchmark | Baseline | Current | Speedup |
|---|---|---|---|
| `pair_count` (1M-token, parallel SIMD) | 6.4 ms scalar | 330 µs | ~19× |
| `find_pair` (1M tokens, single pair) | 241 µs scalar | 141 µs (AVX2) | 1.7× |
| `encode` sequential (100 merges, 1MB) | 38 ms | ~10 ms (SIMD find_pair) | ~4× |
| `encode` parallel+SIMD (100 merges, 1MB) | — | ~4 ms | — |
| `train` (200KB, 500 merges) | ~125 ms | ~83 ms | ~1.5× |
| `Trainer::new` (200KB init) | — | 2.9 ms | — |
| `pos_scan` (200K tokens, position build) | 6.2 ms (BTreeSet) | 2.3 ms (FxHashSet) | 2.7× |
