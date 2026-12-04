//! # em-analytic
//!
//! Level L0 of AntennaSim: antennas with an **assumed** current distribution, evaluated with
//! closed-form far fields. They are exact for the model they describe (and serve as
//! references for the numerical engines), but they ignore how the real current adjusts to
//! the wire radius, the feed and nearby conductors.
//!
//! - [`LinearDipole`]: Hertzian (uniform current), short (triangular) and arbitrary-length
//!   (sinusoidal) dipoles, with any position and orientation.
//! - [`Monopole`]: vertical sinusoidal monopole over an infinite PEC ground (image theory).
//! - [`CircularLoop`]: loop with uniform current (small loop as its limit).
//! - [`Isotropic`]: non-physical isotropic point source, for array-factor studies.
//! - [`induced_emf`]: self and mutual impedances of sinusoidal dipoles by the induced EMF
//!   method.
//!
//! All models implement [`em_post::Radiator`]. Conventions are those of `PLAN.md` §3:
//! `e^{+jωt}`, SI units, peak amplitudes.

pub mod circular_loop;
pub mod dipole;
pub mod induced_emf;
pub mod isotropic;
pub mod monopole;

pub use circular_loop::CircularLoop;
pub use dipole::{CurrentDistribution, LinearDipole};
pub use induced_emf::Filament;
pub use isotropic::Isotropic;
pub use monopole::Monopole;

/// sin(x)/x, with the limit 1 at x = 0.
#[inline]
pub(crate) fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-8 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}
