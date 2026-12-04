//! Isotropic point source.
//!
//! No real antenna radiates the same vector field in every direction (a tangent vector
//! field on the sphere must vanish somewhere). This model returns **F** = A θ̂, so that
//! |**F**| is constant: it is the "scalar" element used to study array factors on their
//! own. U = |A|²/(2η₀), P_rad = 4πU, D = 1.

use em_core::{C64, CVec3, Vec3};
use em_post::{Direction, Radiator};

/// Isotropic point source at the origin with far-field amplitude `amplitude` (V).
#[derive(Debug, Clone, PartialEq)]
pub struct Isotropic {
    pub frequency: f64,
    pub amplitude: C64,
}

impl Isotropic {
    pub fn new(frequency: f64) -> Self {
        Self {
            frequency,
            amplitude: C64::new(1.0, 0.0),
        }
    }
}

impl Radiator for Isotropic {
    fn frequency(&self) -> f64 {
        self.frequency
    }

    fn far_field(&self, r_hat: Vec3) -> CVec3 {
        let d = Direction::from_vector(r_hat);
        CVec3::from_real(Vec3::theta_hat(d.theta, d.phi), self.amplitude)
    }

    fn extent(&self) -> f64 {
        0.0
    }
}
