use rustc_hash::FxHashMap as HashMap;

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

use byte_pair_encoding::{bpe, parallel, simd};

// ── Synthetic corpus helpers ──────────────────────────────────────────────────

/// Simulate text-like bytes: mostly lowercase ASCII + spaces.
/// Uses a fixed pattern so benchmarks are fully reproducible.
fn make_text_corpus(size: usize) -> Vec<u8> {
    let pattern = b"the quick brown fox jumps over the lazy dog ";
    pattern.iter().cycle().copied().take(size).collect()
}

/// All-byte corpus: cycles through 0..=255 so every pair combination appears.
fn make_all_bytes_corpus(size: usize) -> Vec<u8> {
    (0u8..=255).cycle().take(size).collect()
}

fn to_tokens(corpus: &[u8]) -> Vec<u32> {
    corpus.iter().map(|&b| b as u32).collect()
}

// ── Benchmark groups ──────────────────────────────────────────────────────────

/// Compare scalar / SIMD / parallel-SIMD for the initial O(T) pair count.
fn bench_pair_count(c: &mut Criterion) {
    let corpus = make_text_corpus(1_000_000);
    let tokens = to_tokens(&corpus);

    let mut group = c.benchmark_group("pair_count");
    group.throughput(Throughput::Elements(tokens.len() as u64));

    group.bench_function("scalar", |b| {
        b.iter(|| {
            let mut counts = HashMap::default();
            simd::count_pairs_scalar(black_box(&tokens), &mut counts);
            counts
        })
    });

    group.bench_function("simd_avx2", |b| {
        b.iter(|| {
            let mut counts = HashMap::default();
            simd::count_pairs(black_box(&tokens), &mut counts);
            counts
        })
    });

    group.bench_function("parallel_simd", |b| {
        b.iter(|| parallel::count_pairs_parallel(black_box(&tokens), 256))
    });

    group.finish();
}

/// Compare scalar / AVX2 for locating all occurrences of a single pair.
fn bench_find_pair(c: &mut Criterion) {
    let corpus = make_text_corpus(1_000_000);
    let tokens = to_tokens(&corpus);
    // 't'=116, 'h'=104 — a common pair in the pattern
    let (pa, pb) = (b't' as u32, b'h' as u32);

    let mut group = c.benchmark_group("find_pair");
    group.throughput(Throughput::Elements(tokens.len() as u64));

    group.bench_function("scalar", |bencher| {
        bencher.iter(|| simd::find_pair_scalar(black_box(&tokens), pa, pb))
    });

    group.bench_function("simd_avx2", |bencher| {
        bencher.iter(|| simd::find_pair(black_box(&tokens), pa, pb))
    });

    group.finish();
}

/// Compare SIMD-init vs parallel-SIMD-init for full BPE training.
/// Also varies n_merges to show how cost scales.
fn bench_train(c: &mut Criterion) {
    // 200 KB text — small enough for sub-second training iterations in Criterion.
    let corpus = make_text_corpus(200_000);

    let mut group = c.benchmark_group("train");
    group.throughput(Throughput::Bytes(corpus.len() as u64));
    // Criterion default is to run until 5 s of wallclock; cap sample count so
    // the suite finishes in a reasonable time.
    group.sample_size(10);

    for &n in &[50usize, 200, 500] {
        group.bench_with_input(BenchmarkId::new("simd_init", n), &n, |b, &n| {
            b.iter(|| {
                let mut trainer = bpe::Trainer::new(black_box(&corpus));
                trainer.train(n)
            })
        });

        group.bench_with_input(BenchmarkId::new("parallel_init", n), &n, |b, &n| {
            b.iter(|| {
                let mut trainer = bpe::Trainer::new_parallel(black_box(&corpus));
                trainer.train(n)
            })
        });
    }

    group.finish();
}

/// Compare sequential encode vs parallel+SIMD encode on a large corpus.
fn bench_encode(c: &mut Criterion) {
    // Learn merge rules from a small sample.
    let train_corpus = make_all_bytes_corpus(20_000);
    let mut trainer = bpe::Trainer::new(&train_corpus);
    let merges = trainer.train(100);
    let encoder = bpe::Encoder::from_merges(&merges);

    // Encode a much larger corpus.
    let encode_corpus = make_text_corpus(1_000_000);

    let mut group = c.benchmark_group("encode");
    group.throughput(Throughput::Bytes(encode_corpus.len() as u64));

    group.bench_function("sequential", |b| {
        b.iter(|| encoder.encode(black_box(&encode_corpus)))
    });

    group.bench_function("parallel_simd", |b| {
        b.iter(|| parallel::encode_parallel(black_box(&encode_corpus), &merges))
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_pair_count,
    bench_find_pair,
    bench_train,
    bench_encode
);
criterion_main!(benches);
