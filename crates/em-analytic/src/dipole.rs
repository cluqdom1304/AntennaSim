//! Straight dipoles with an assumed current distribution.
//!
//! A dipole of total length L = 2h, centred at **c** and oriented along the unit vector û,
//! carries the current I(s) û for s ∈ [−h, h]. Its far field is
//!
//! **F**(r̂) = −j (kη₀/4π) N(u) (û − u r̂) e^{jk r̂·**c**},  u = r̂·û,
//!
//! with the current moment N(u) = ∫ I(s) e^{jksu} ds:
//!
//! | Distribution | I(s) | N(u) | Reference current |
//! |---|---|---|---|
//! | Uniform (Hertzian) | I₀ | I₀ L (phase along the element neglected) | terminal |
//! | Triangular (short) | I₀ (1 − \|s\|/h) | I₀ h sinc²(khu/2) | terminal |
//! | Sinusoidal | I_m sin k(h − \|s\|) | 2 I_m [cos(khu) − cos kh] / (k(1 − u²)) | maximum I_m |
//!
//! For the sinusoidal case 2[cos(khu) − cos kh]/(1 − u²) is evaluated as
//! 4·S(1+u)·S(1−u) with S(t) = sin(kht/2)/t, which is regular along the axis.
//! For û = ẑ this reduces to Balanis' E_θ = jη I_m [cos(kh cos θ) − cos kh] / (2π sin θ).

use em_core::complex::J;
use em_core::constants::{ETA0, EULER_GAMMA, wavenumber};
use em_core::special::{ci, si};
use em_core::{C64, CVec3, Vec3};
use em_post::Radiator;

use crate::induced_emf::Filament;
use crate::sinc;

/// Assumed current distribution along a dipole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurrentDistribution {
    /// Uniform current: the ideal (Hertzian, infinitesimal) dipole. Valid for L ≪ λ/50.
    Uniform,
    /// Triangular current, zero at the ends: the short dipole. Valid for L ≲ λ/10.
    Triangular,
    /// Standing-wave sinusoidal current: thin dipoles of any length.
    Sinusoidal,
}

/// A straight dipole with an assumed current distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearDipole {
    /// Frequency, Hz.
    pub frequency: f64,
    /// Total length L, m.
    pub length: f64,
    pub distribution: CurrentDistribution,
    /// Centre (feed point), m.
    pub center: Vec3,
    /// Unit vector along the wire.
    pub axis: Vec3,
    /// Reference current, A (peak): the terminal current for `Uniform` and `Triangular`,
    /// the maximum (loop) current I_m for `Sinusoidal`.
    pub current: C64,
}

impl LinearDipole {
    /// Dipole at the origin along +Z with a reference current of 1 A.
    pub fn new(frequency: f64, length: f64, distribution: CurrentDistribution) -> Self {
        assert!(
            frequency > 0.0 && length > 0.0,
            "frequency and length must be > 0"
        );
        Self {
            frequency,
            length,
            distribution,
            center: Vec3::ZERO,
            axis: Vec3::Z,
            current: C64::new(1.0, 0.0),
        }
    }

    /// Ideal (Hertzian) dipole of length `length`.
    pub fn hertzian(frequency: f64, length: f64) -> Self {
        Self::new(frequency, length, CurrentDistribution::Uniform)
    }

    /// Short dipole (triangular current).
    pub fn short(frequency: f64, length: f64) -> Self {
        Self::new(frequency, length, CurrentDistribution::Triangular)
    }

    /// Thin dipole with sinusoidal current.
    pub fn sinusoidal(frequency: f64, length: f64) -> Self {
        Self::new(frequency, length, CurrentDistribution::Sinusoidal)
    }

    pub fn with_center(mut self, center: Vec3) -> Self {
        self.center = center;
        self
    }

    /// Sets the orientation; `axis` need not be normalized.
    pub fn with_axis(mut self, axis: Vec3) -> Self {
        self.axis = axis.normalized();
        self
    }

    pub fn with_current(mut self, current: C64) -> Self {
        self.current = current;
        self
    }

    /// Half-length h = L/2, m.
    pub fn half_length(&self) -> f64 {
        0.5 * self.length
    }

    /// Electrical half-length kh, rad.
    pub fn kh(&self) -> f64 {
        wavenumber(self.frequency) * self.half_length()
    }

    /// Current at position `s` along the wire (s = 0 at the feed), A.
    pub fn current_at(&self, s: f64) -> C64 {
        let h = self.half_length();
        if s.abs() > h {
            return C64::ZERO;
        }
        let shape = match self.distribution {
            CurrentDistribution::Uniform => 1.0,
            CurrentDistribution::Triangular => 1.0 - s.abs() / h,
            CurrentDistribution::Sinusoidal => (wavenumber(self.frequency) * (h - s.abs())).sin(),
        };
        self.current * shape
    }

    /// Current at the feed point, A. For a sinusoidal dipole I(0) = I_m sin kh, which
    /// vanishes when L is a whole number of wavelengths.
    pub fn input_current(&self) -> C64 {
        self.current_at(0.0)
    }

    /// Current moment N(u)/I_ref, m (real because the current is symmetric).
    fn moment(&self, u: f64) -> f64 {
        let k = wavenumber(self.frequency);
        let h = self.half_length();
        match self.distribution {
            CurrentDistribution::Uniform => self.length,
            CurrentDistribution::Triangular => {
                let s = sinc(0.5 * k * h * u);
                h * s * s
            }
            CurrentDistribution::Sinusoidal => {
                let kh = k * h;
                let s = |t: f64| 0.5 * kh * sinc(0.5 * kh * t);
                4.0 * s(1.0 + u) * s(1.0 - u) / k
            }
        }
    }

    /// Radiation resistance referred to the reference current (closed form), Ω:
    /// P_rad = ½ |I_ref|² R.
    ///
    /// - Uniform: R = η₀ (kL)²/(6π) (= 80π²(L/λ)² with η₀ ≈ 120π).
    /// - Triangular: a quarter of the uniform value, η₀(kL)²/(24π) (= 20π²(L/λ)²). This is
    ///   the short-dipole limit; the exact value for the triangular current is lower by a
    ///   relative (kL)²/120 approximately. [`em_post::radiated_power`] gives the exact one.
    /// - Sinusoidal: Balanis (8-60a), referred to I_m. Exact, but it loses relative
    ///   accuracy for very short dipoles by cancellation (about 10⁻⁹ at L = λ/100).
    pub fn radiation_resistance(&self) -> f64 {
        let kl = wavenumber(self.frequency) * self.length;
        match self.distribution {
            CurrentDistribution::Uniform => ETA0 * kl * kl / (6.0 * std::f64::consts::PI),
            CurrentDistribution::Triangular => ETA0 * kl * kl / (24.0 * std::f64::consts::PI),
            CurrentDistribution::Sinusoidal => sinusoidal_radiation_resistance(kl),
        }
    }

    /// The current filament of this dipole, for the induced EMF method.
    pub fn filament(&self) -> Filament {
        Filament {
            center: self.center,
            axis: self.axis,
            half_length: self.half_length(),
        }
    }
}

/// Radiation resistance of a sinusoidal dipole of electrical length kl, referred to the
/// loop current (Balanis, *Antenna Theory*, eq. 8-60a), Ω.
pub fn sinusoidal_radiation_resistance(kl: f64) -> f64 {
    let (s, c) = kl.sin_cos();
    ETA0 / std::f64::consts::TAU
        * (EULER_GAMMA + kl.ln() - ci(kl)
            + 0.5 * s * (si(2.0 * kl) - 2.0 * si(kl))
            + 0.5 * c * (EULER_GAMMA + (0.5 * kl).ln() + ci(2.0 * kl) - 2.0 * ci(kl)))
}

impl Radiator for LinearDipole {
    fn frequency(&self) -> f64 {
        self.frequency
    }

    fn far_field(&self, r_hat: Vec3) -> CVec3 {
        let k = wavenumber(self.frequency);
        let u = r_hat.dot(self.axis);
        let transverse = self.axis - r_hat * u;
        let phase = C64::from_polar(1.0, k * r_hat.dot(self.center));
        let scalar = -J * (k * ETA0 / (4.0 * std::f64::consts::PI)) * self.moment(u);
        CVec3::from_real(transverse, scalar * self.current * phase)
    }

    fn extent(&self) -> f64 {
        self.center.norm() + self.half_length()
    }
}
