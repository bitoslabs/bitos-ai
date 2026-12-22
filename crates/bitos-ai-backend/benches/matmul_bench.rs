//! Criterion benchmarks for `512x512` and `1024x1024` CPU MatMul throughput (T-01.5).

use bitos_ai_backend::{Backend, CpuBackend};
use bitos_ai_core::{DType, Device, Tensor};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

fn bench_matmul(c: &mut Criterion) {
    let backend = CpuBackend::new();
    let mut group = c.benchmark_group("cpu_matmul_f32");
    group.sample_size(10);

    for &dim in &[512usize, 1024usize] {
        let lhs = Tensor::randn([dim, dim], 42, DType::F32, Device::Cpu)
            .expect("benchmark lhs tensor allocation");
        let rhs = Tensor::randn([dim, dim], 43, DType::F32, Device::Cpu)
            .expect("benchmark rhs tensor allocation");

        // 2 * N^3 floating-point ops per N x N matmul (multiply + add).
        let flops = 2 * (dim as u64).pow(3);
        group.throughput(Throughput::Elements(flops));
        group.bench_with_input(BenchmarkId::new("square", dim), &dim, |b, _| {
            b.iter(|| {
                let out = backend
                    .matmul(black_box(&lhs), black_box(&rhs))
                    .expect("matmul succeeded");
                black_box(out)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_matmul);
criterion_main!(benches);
