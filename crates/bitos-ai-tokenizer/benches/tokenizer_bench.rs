//! Criterion benchmark for multilingual (EN/TH/LO/code) BPE encode throughput (T-01.5 / T-03.3).

use bitos_ai_tokenizer::{BpeTrainer, BpeTrainerConfig, Tokenizer};
use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};

fn bench_bpe_encode(c: &mut Criterion) {
    let sample_docs = [
        "BitOS Intelligence is an open local-first Rust AI engine. ",
        "สวัสดีครับ BitOS Intelligence ปัญญาประดิษฐ์แบบกระจายศูนย์ ",
        "ສະບາຍດີ ພາສາລາວ BitOS Intelligence ປັນຍາປະດິດແບບກະຈາຍສູນ ",
        "fn matmul(lhs: &Tensor, rhs: &Tensor) -> CoreResult<Tensor> { lhs.matmul(rhs) }\n",
    ];
    let train_corpus: Vec<&str> = sample_docs.iter().copied().cycle().take(200).collect();
    let tok = BpeTrainer::new(BpeTrainerConfig::new(512))
        .expect("valid config")
        .train(train_corpus)
        .expect("BPE training succeeded");

    let payload: String = sample_docs.iter().copied().cycle().take(400).collect();
    let mut group = c.benchmark_group("bpe_encode_multilingual");
    group.throughput(Throughput::Bytes(payload.len() as u64));
    group.bench_function("en_th_lo_code", |b| {
        b.iter(|| {
            let ids = tok.encode(black_box(&payload)).expect("encode succeeded");
            black_box(ids)
        });
    });
    group.finish();
}

criterion_group!(benches, bench_bpe_encode);
criterion_main!(benches);
