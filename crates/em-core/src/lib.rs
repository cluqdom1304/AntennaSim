//! # em-core
//!
//! Numerical foundation of AntennaSim: physical constants, complex numbers and vectors,
//! quadratures and special functions.
//!
//! Project conventions (see `PLAN.md`, §3): phasors with `e^{+jωt}`, SI units,
//! spherical coordinates with θ from +Z and φ from +X, peak amplitudes.

pub mod complex;
pub mod constants;
pub mod quadrature;
pub mod special;

pub use complex::{C64, CVec3, Vec3};
