//! The common far-field interface.

use em_core::constants::{ETA0, wavenumber};
use em_core::{C64, CVec3, Vec3};

/// Region of space where a radiator produces fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Domain {
    /// Free space: fields in every direction.
    #[default]
    FullSphere,
    /// Source over an infinite ground plane at z = 0: fields only for z ≥ 0.
    UpperHemisphere,
}

impl Domain {
    /// Whether the direction `r_hat` belongs to the domain.
    #[inline]
    pub fn contains(self, r_hat: Vec3) -> bool {
        match self {
            Domain::FullSphere => true,
            Domain::UpperHemisphere => r_hat.z >= 0.0,
        }
    }

    /// Solid angle of the domain, sr.
    pub fn solid_angle(self) -> f64 {
        match self {
            Domain::FullSphere => 2.0 * std::f64::consts::TAU,
            Domain::UpperHemisphere => std::f64::consts::TAU,
        }
    }
}

/// Anything that produces a far field: the common engine interface.
///
/// Implementors return **F**(r̂) with **E**(r) = **F** e^{−jkr}/r. **F** must be transverse
/// (**F**·r̂ = 0). Directions outside [`Radiator::domain`] are never evaluated by this
/// crate's functions, which treat the field there as zero.
pub trait Radiator {
    /// Operating frequency, Hz.
    fn frequency(&self) -> f64;

    /// Far-field vector **F**(r̂), in volts, for the unit direction `r_hat`.
    fn far_field(&self, r_hat: Vec3) -> CVec3;

    /// Radius of a sphere centred at the origin that contains every source, m.
    ///
    /// It bounds the angular bandwidth of the pattern and is used to choose integration
    /// and sampling densities.
    fn extent(&self) -> f64;

    /// Region where the radiator produces fields.
    fn domain(&self) -> Domain {
        Domain::FullSphere
    }

    /// Free-space wavenumber k = 2πf/c, rad/m.
    fn wavenumber(&self) -> f64 {
        wavenumber(self.frequency())
    }
}

impl<T: Radiator + ?Sized> Radiator for &T {
    fn frequency(&self) -> f64 {
        (**self).frequency()
    }
    fn far_field(&self, r_hat: Vec3) -> CVec3 {
        (**self).far_field(r_hat)
    }
    fn extent(&self) -> f64 {
        (**self).extent()
    }
    fn domain(&self) -> Domain {
        (**self).domain()
    }
    fn wavenumber(&self) -> f64 {
        (**self).wavenumber()
    }
}

impl<T: Radiator + ?Sized> Radiator for Box<T> {
    fn frequency(&self) -> f64 {
        (**self).frequency()
    }
    fn far_field(&self, r_hat: Vec3) -> CVec3 {
        (**self).far_field(r_hat)
    }
    fn extent(&self) -> f64 {
        (**self).extent()
    }
    fn domain(&self) -> Domain {
        (**self).domain()
    }
    fn wavenumber(&self) -> f64 {
        (**self).wavenumber()
    }
}

/// Radiation intensity U(r̂) = |**F**|²/(2η₀), W/sr; zero outside the radiator's domain.
#[inline]
pub fn radiation_intensity<R: Radiator + ?Sized>(src: &R, r_hat: Vec3) -> f64 {
    if !src.domain().contains(r_hat) {
        return 0.0;
    }
    src.far_field(r_hat).norm_sqr() / (2.0 * ETA0)
}

/// Spherical components (F_θ, F_φ) of a far-field vector in the direction (θ, φ).
#[inline]
pub fn spherical_components(f: CVec3, theta: f64, phi: f64) -> (C64, C64) {
    (
        f.dot_real(Vec3::theta_hat(theta, phi)),
        f.dot_real(Vec3::phi_hat(phi)),
    )
}
