//! Differentiable neural network primitives (T-02.6).
//!
//! Composable building blocks for MLPs and Transformers:
//! [`Linear`], [`Embedding`], [`RmsNorm`], [`LayerNorm`], [`silu`], [`gelu`],
//! [`Dropout`], and [`CrossEntropyLoss`].

pub mod activations;
pub mod layers;
pub mod loss;
pub mod norm;

pub use activations::{gelu, silu};
pub use layers::{Dropout, Embedding, Linear};
pub use loss::{CrossEntropyLoss, cross_entropy_loss};
pub use norm::{LayerNorm, RmsNorm};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::{GradCheckConfig, Var, check_grad};
    use crate::tensor::Tensor;

    #[test]
    fn grad_check_activations_norms_embedding_and_loss() {
        let cfg = GradCheckConfig::default();
        let x = Tensor::from_slice(&[0.5, -0.7, 1.2, -0.3, 0.8, 0.4], [2, 3]).unwrap();
        let w = Tensor::from_slice(&[0.6, -0.4, 0.9, -0.5, 0.7, 0.2], [2, 3]).unwrap();

        // SiLU
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            silu(&xs[0])?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        // GeLU
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            gelu(&xs[0])?.mul(&Var::constant(w.clone()))?.sum_all()
        })
        .unwrap();

        // RMSNorm
        let rms = RmsNorm::new(3, 1e-5).unwrap();
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            rms.forward(&xs[0])?
                .mul(&Var::constant(w.clone()))?
                .sum_all()
        })
        .unwrap();

        // LayerNorm
        let ln = LayerNorm::new(3, 1e-5).unwrap();
        check_grad(std::slice::from_ref(&x), cfg, |xs| {
            ln.forward(&xs[0])?
                .mul(&Var::constant(w.clone()))?
                .sum_all()
        })
        .unwrap();

        // Embedding lookup (including repeated token index 1 to test gradient accumulation)
        let emb_w =
            Tensor::from_slice(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [3, 3]).unwrap();
        check_grad(std::slice::from_ref(&emb_w), cfg, |xs| {
            Var::embedding_lookup(&xs[0], &[1, 0, 1], [3])?
                .mul(&Var::constant(Tensor::ones(
                    [3, 3],
                    crate::DType::F32,
                    crate::Device::Cpu,
                )?))?
                .sum_all()
        })
        .unwrap();

        // CrossEntropyLoss (with ignore_index)
        let ce = CrossEntropyLoss::with_ignore_index(99);
        let logits =
            Tensor::from_slice(&[0.4, -0.2, 0.9, -0.5, 1.1, 0.2, 0.3, 0.3, 0.3], [3, 3]).unwrap();
        check_grad(std::slice::from_ref(&logits), cfg, |xs| {
            ce.forward(&xs[0], &[2, 1, 99])
        })
        .unwrap();
    }

    #[test]
    fn dropout_is_deterministic_and_identity_in_eval() {
        let x = Var::param(Tensor::ones([4, 8], crate::DType::F32, crate::Device::Cpu).unwrap());
        let drop = Dropout::new(0.5).unwrap();

        let eval_out = drop.forward(&x, false, 42).unwrap();
        assert_eq!(eval_out.data().as_f32_slice().unwrap(), &[1.0; 32]);

        let train_a = drop.forward(&x, true, 42).unwrap();
        let train_b = drop.forward(&x, true, 42).unwrap();
        assert_eq!(
            train_a.data().as_f32_slice().unwrap(),
            train_b.data().as_f32_slice().unwrap()
        );
        // Active elements must be scaled by 1 / (1 - 0.5) = 2.0
        assert!(
            train_a
                .data()
                .as_f32_slice()
                .unwrap()
                .iter()
                .all(|&v| v == 0.0 || (v - 2.0).abs() < 1e-6)
        );
    }

    #[test]
    fn two_layer_mlp_converges_to_near_zero_loss_on_synthetic_data() {
        // Non-linear 4-quadrant classification dataset (8 samples, 2 features, 4 classes).
        let x_data = Tensor::from_slice(
            &[
                1.0, 1.0, // class 0
                1.2, 0.8, // class 0
                -1.0, 1.0, // class 1
                -0.8, 1.2, // class 1
                -1.0, -1.0, // class 2
                -1.2, -0.8, // class 2
                1.0, -1.0, // class 3
                0.8, -1.2, // class 3
            ],
            [8, 2],
        )
        .unwrap();
        let targets = [0usize, 0, 1, 1, 2, 2, 3, 3];

        let mut fc1 = Linear::new(2, 16, true, 101).unwrap();
        let mut norm = RmsNorm::new(16, 1e-5).unwrap();
        let mut fc2 = Linear::new(16, 4, true, 202).unwrap();
        let loss_fn = CrossEntropyLoss::new();

        let x = Var::constant(x_data);
        let lr = 0.25f32;
        let mut initial_loss = 0.0f32;
        let mut final_loss = 0.0f32;

        for step in 0..200 {
            let h = silu(&fc1.forward(&x).unwrap()).unwrap();
            let h = norm.forward(&h).unwrap();
            let logits = fc2.forward(&h).unwrap();
            let loss = loss_fn.forward(&logits, &targets).unwrap();
            let loss_val = loss.data().sum_all().unwrap();

            if step == 0 {
                initial_loss = loss_val;
            }
            final_loss = loss_val;

            let store = loss.backward().unwrap();

            // SGD parameter update
            for param in fc1
                .parameters_mut()
                .into_iter()
                .chain(norm.parameters_mut())
                .chain(fc2.parameters_mut())
            {
                let grad = store.get(param).unwrap();
                let updated = param.data().sub(&grad.mul_scalar(lr).unwrap()).unwrap();
                *param = Var::param(updated);
            }
        }

        assert!(
            initial_loss > 0.5,
            "expected non-trivial initial loss, got {initial_loss}"
        );
        assert!(
            final_loss < 0.05,
            "2-layer MLP did not converge to near-zero loss: initial={initial_loss}, final={final_loss}"
        );

        let h = norm
            .forward(&silu(&fc1.forward(&x).unwrap()).unwrap())
            .unwrap();
        let final_logits = fc2.forward(&h).unwrap();
        let preds = final_logits.data().argmax(1).unwrap();
        assert_eq!(preds, targets);
    }
}
