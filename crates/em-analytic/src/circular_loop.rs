//! Circular loop with uniform current.
//!
//! A loop of radius a, normal m̂ and uniform current I radiates (Balanis §5.3)
//!
//! E_φ = η₀ k a I J₁(ka sin ψ) / 2 · e^{−jkr}/r,
//!
//! with ψ the angle from the normal. As a vector, **F** = (η₀ k a I/2) J₁(ka sin ψ)/sin ψ ·
//! (m̂ × r̂). The uniform-current assumption is only realistic for C = 2πa ≲ λ/10; in that
//! limit J₁(x) ≈ x/2 gives the small loop (magnetic dipole), with
//! R_r = η₀ π (ka)⁴/6 = 20π²(C/λ)⁴ (η₀ ≈ 120π) and D = 1.5.

use em_core::constants::{ETA0, wavenumber};
use em_core::special::bessel_j1;
use em_core::{C64, CVec3, Vec3};
use em_post::Radiator;

/// Circular loop with uniform current.
#[derive(Debug, Clone, PartialEq)]
pub struct CircularLoop {
    pub frequency: f64,
    /// Loop radius a, m.
    pub radius: f64,
    pub center: Vec3,
    /// Unit normal m̂ (the current circulates counter-clockwise around it).
    pub axis: Vec3,
    /// Loop current, A (peak).
    pub current: C64,
}

impl CircularLoop {
    /// Loop of radius `radius` in the XY plane, centred at the origin, current 1 A.
    pub fn new(frequency: f64, radius: f64) -> Self {
        assert!(
            frequency > 0.0 && radius > 0.0,
            "frequency and radius must be > 0"
        );
        Self {
            frequency,
            radius,
            center: Vec3::ZERO,
            axis: Vec3::Z,
            current: C64::new(1.0, 0.0),
        }
    }

    pub fn with_center(mut self, center: Vec3) -> Self {
        self.center = center;
        self
    }

    pub fn with_axis(mut self, axis: Vec3) -> Self {
        self.axis = axis.normalized();
        self
    }

    pub fn with_current(mut self, current: C64) -> Self {
        self.current = current;
        self
    }

    /// Circumference C = 2πa, m.
    pub fn circumference(&self) -> f64 {
        std::f64::consts::TAU * self.radius
    }

    /// Radiation resistance of the small-loop limit, η₀π(ka)⁴/6, Ω.
    pub fn small_loop_radiation_resistance(&self) -> f64 {
        let ka = wavenumber(self.frequency) * self.radius;
        ETA0 * std::f64::consts::PI * ka.powi(4) / 6.0
    }
}

/// J₁(x)/x for real x, with the limit 1/2 at x = 0.
fn j1_over_x(x: f64) -> f64 {
    if x.abs() < 1e-6 {
        0.5 - x * x / 16.0
    } else {
        bessel_j1(C64::new(x, 0.0)).re / x
    }
}

impl Radiator for CircularLoop {
    fn frequency(&self) -> f64 {
        self.frequency
    }

    fn far_field(&self, r_hat: Vec3) -> CVec3 {
        let k = wavenumber(self.frequency);
        let ka = k * self.radius;
        let c = self.axis.cross(r_hat); // |c| = sin ψ, along φ̂
        let x = ka * c.norm();
        let phase = C64::from_polar(1.0, k * r_hat.dot(self.center));
        let scalar = 0.5 * ETA0 * k * self.radius * ka * j1_over_x(x);
        CVec3::from_real(c, self.current * phase * scalar)
    }

    fn extent(&self) -> f64 {
        self.center.norm() + self.radius
    }
}
