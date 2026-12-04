//! # em-core
//!
//! Base numérica de AntennaSim: constantes físicas, números y vectores complejos,
//! cuadraturas y funciones especiales.
//!
//! Convenios del proyecto (ver `PLAN.md`, §3): fasores con `e^{+jωt}`, unidades SI,
//! coordenadas esféricas con θ desde +Z y φ desde +X, amplitudes de pico.

pub mod complex;
pub mod constants;
pub mod quadrature;
pub mod special;

pub use complex::{C64, CVec3, Vec3};
