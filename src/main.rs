use byte_pair_encoding::{bpe, parallel};

use std::env;
use std::fs;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 3 {
        eprintln!(
            "Usage: {} <input_file> <n_merges> [--verbose] [--parallel] [--parallel-encode]",
            args[0]
        );
        std::process::exit(1);
    }

    let input_path = &args[1];
    let n_merges: usize = args[2]
        .parse()
        .expect("n_merges must be a positive integer");
    let verbose = args.iter().any(|s| s == "--verbose");
    let parallel_init = args.iter().any(|s| s == "--parallel");
    let parallel_encode = args.iter().any(|s| s == "--parallel-encode");

    let corpus = fs::read(input_path).expect("Failed to read input file");
    println!("Corpus: {} bytes", corpus.len());

    // Training — SIMD initial count by default, parallel SIMD with --parallel.
    let t0 = Instant::now();
    let mut trainer = if parallel_init {
        bpe::Trainer::new_parallel(&corpus)
    } else {
        bpe::Trainer::new(&corpus)
    };
    let merges = trainer.train(n_merges);
    let train_ms = t0.elapsed().as_millis();

    println!(
        "Trained {} merges in {}ms  ({} → {} tokens, {:.2}x compression)  [init: {}]",
        merges.len(),
        train_ms,
        corpus.len(),
        trainer.n_active,
        corpus.len() as f64 / trainer.n_active as f64,
        if parallel_init {
            "parallel SIMD"
        } else {
            "SIMD"
        },
    );

    if verbose {
        for ((a, b), c) in &merges {
            println!("  {} + {} -> {}", a, b, c);
        }
    }

    // Encoding.
    let t1 = Instant::now();
    let encoded = if parallel_encode {
        parallel::encode_parallel(&corpus, &merges)
    } else {
        bpe::Encoder::from_merges(&merges).encode(&corpus)
    };
    let encode_ms = t1.elapsed().as_millis();

    println!(
        "Encode: {} tokens in {}ms  [{}]",
        encoded.len(),
        encode_ms,
        if parallel_encode {
            "parallel+SIMD"
        } else {
            "sequential"
        },
    );

    // Verify roundtrip.
    let decoder = bpe::Encoder::from_merges(&merges);
    assert_eq!(
        decoder.decode(&encoded),
        corpus,
        "encode/decode roundtrip failed"
    );
    println!("Roundtrip OK");
}
