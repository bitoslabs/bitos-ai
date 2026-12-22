//! Tape-based reverse-mode Autograd engine (T-02.5).
//!
//! Provides differentiable [`Var`] handles, [`GradStore`] gradient lookup,
//! `requires_grad`, `backward()`, `zero_grad()`, and [`check_grad`] numerical verification.

pub mod grad_check;
pub mod var;

pub use grad_check::{GradCheckConfig, check_grad};
pub use var::{GradStore, Var, VarId};
