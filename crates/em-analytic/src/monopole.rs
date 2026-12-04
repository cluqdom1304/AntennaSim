//! Vertical monopole over an infinite perfectly conducting ground plane.
//!
//! By image theory a monopole of height h with its base at the origin is equivalent, in the
//! upper half-space, to a sinusoidal dipole of total length 2h in free space. Hence, for
//! the same current:
//!
//! - the field for z ≥ 0 is that of the dipole and is zero below the ground;
//! - the radiated power is half the dipole's, so the directivity doubles (+3.01 dB);
//! - the input impedance is half the dipole's.

use em_core::{C64, CVec3, Vec3};
use em_post::{Domain, Radiator};

use crate::dipole::LinearDipole;
use crate::induced_emf;

/// Vertical monopole of height h with sinusoidal current, base at the origin, over an
/// infinite PEC plane at z = 0.
#[derive(Debug, Clone, PartialEq)]
pub struct Monopole {
    image_dipole: LinearDipole,
}

impl Monopole {
    /// Monopole of height `height` with maximum current I_m = 1 A.
    pub fn new(frequency: f64, height: f64) -> Self {
        Self {
            image_dipole: LinearDipole::sinusoidal(frequency, 2.0 * height),
        }
    }

    /// Sets the maximum (loop) current I_m.
    pub fn with_current(mut self, current: C64) -> Self {
        self.image_dipole.current = current;
        self
    }

    pub fn height(&self) -> f64 {
        self.image_dipole.half_length()
    }

    /// The equivalent free-space dipole (monopole plus its image).
    pub fn equivalent_dipole(&self) -> &LinearDipole {
        &self.image_dipole
    }

    /// Radiation resistance referred to I_m, Ω: half that of the equivalent dipole.
    pub fn radiation_resistance(&self) -> f64 {
        0.5 * self.image_dipole.radiation_resistance()
    }

    /// Impedance referred to I_m by the induced EMF method, for a wire of radius `radius`.
    pub fn loop_impedance(&self, radius: f64) -> C64 {
        let k = self.wavenumber();
        0.5 * induced_emf::self_impedance(k, &self.image_dipole.filament(), radius)
    }

    /// Input impedance (referred to the base current), Ω. `None` when the base current
    /// vanishes (height a multiple of λ/2).
    pub fn input_impedance(&self, radius: f64) -> Option<C64> {
        let kh = self.image_dipole.kh();
        induced_emf::loop_to_input(self.loop_impedance(radius), kh, kh)
    }
}

impl Radiator for Monopole {
    fn frequency(&self) -> f64 {
        self.image_dipole.frequency
    }

    fn far_field(&self, r_hat: Vec3) -> CVec3 {
        if r_hat.z < 0.0 {
            CVec3::ZERO
        } else {
            self.image_dipole.far_field(r_hat)
        }
    }

    fn extent(&self) -> f64 {
        self.height()
    }

    fn domain(&self) -> Domain {
        Domain::UpperHemisphere
    }
}
