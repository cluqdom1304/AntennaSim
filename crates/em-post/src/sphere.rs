//! Integration over the sphere: radiated power, pattern maximum and directivity.
//!
//! # Quadrature
//!
//! The integral ∮ g(r̂) dΩ is computed as ∫_{−1}^{1} ∫_0^{2π} g dφ du with u = cos θ:
//! Gauss-Legendre in u (no sin θ weight needed, exact for polynomials of degree ≤ 2n−1) and
//! the trapezoidal rule in φ (exact for trigonometric polynomials of degree < n_φ).
//!
//! A source contained in a sphere of radius R has a pattern **F** that is, to machine
//! precision, a combination of spherical harmonics of degree ≲ kR + O((kR)^{1/3}), so
//! U ∝ |**F**|² has degree ≲ 2kR. [`SphereQuadrature::for_radiator`] chooses the orders from
//! that bound plus a fixed margin, which makes the rule converge to round-off (tested by
//! doubling the orders).

use std::f64::consts::{PI, TAU};

use em_core::Vec3;
use em_core::quadrature::GaussLegendre;

use crate::optimize::nelder_mead_max;
use crate::radiator::{Domain, Radiator, radiation_intensity};

/// A direction in spherical coordinates (θ from +Z, φ from +X), radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Direction {
    pub theta: f64,
    pub phi: f64,
}

impl Direction {
    pub const fn new(theta: f64, phi: f64) -> Self {
        Self { theta, phi }
    }

    /// Direction of a non-zero vector, with θ ∈ [0, π] and φ ∈ [0, 2π) (φ = 0 on the axis).
    pub fn from_vector(v: Vec3) -> Self {
        let n = v.norm();
        let theta = (v.z / n).clamp(-1.0, 1.0).acos();
        let phi = if v.x == 0.0 && v.y == 0.0 {
            0.0
        } else {
            v.y.atan2(v.x).rem_euclid(TAU)
        };
        Self { theta, phi }
    }

    /// Unit vector r̂(θ, φ).
    pub fn r_hat(self) -> Vec3 {
        Vec3::r_hat(self.theta, self.phi)
    }

    pub fn theta_deg(self) -> f64 {
        self.theta.to_degrees()
    }

    pub fn phi_deg(self) -> f64 {
        self.phi.to_degrees()
    }
}

/// Product quadrature rule on the sphere (or on the upper hemisphere).
#[derive(Debug, Clone)]
pub struct SphereQuadrature {
    domain: Domain,
    cos_theta: Vec<f64>,
    weights: Vec<f64>,
    n_phi: usize,
}

/// Spherical-harmonic degree that bounds U for a radiator (≈ 2kR).
pub(crate) fn band_limit<R: Radiator + ?Sized>(src: &R) -> usize {
    (2.0 * src.wavenumber() * src.extent()).ceil() as usize
}

impl SphereQuadrature {
    /// Rule with `n_theta` Gauss-Legendre nodes in cos θ and `n_phi` uniform nodes in φ.
    pub fn new(n_theta: usize, n_phi: usize, domain: Domain) -> Self {
        assert!(n_phi >= 1, "at least one node in φ");
        let gl = GaussLegendre::new(n_theta);
        let (a, b) = match domain {
            Domain::FullSphere => (-1.0, 1.0),
            Domain::UpperHemisphere => (0.0, 1.0),
        };
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        Self {
            domain,
            cos_theta: gl.nodes().iter().map(|x| mid + half * x).collect(),
            weights: gl.weights().iter().map(|w| w * half).collect(),
            n_phi,
        }
    }

    /// Rule that integrates the radiation intensity of `src` to round-off.
    pub fn for_radiator<R: Radiator + ?Sized>(src: &R) -> Self {
        let l = band_limit(src);
        Self::new(l / 2 + 24, l + 48, src.domain())
    }

    /// Same rule with both orders multiplied by `factor` (convergence checks).
    pub fn refined(&self, factor: usize) -> Self {
        Self::new(
            self.cos_theta.len() * factor,
            self.n_phi * factor,
            self.domain,
        )
    }

    pub fn n_theta(&self) -> usize {
        self.cos_theta.len()
    }

    pub fn n_phi(&self) -> usize {
        self.n_phi
    }

    pub fn domain(&self) -> Domain {
        self.domain
    }

    /// ∫ f(r̂) dΩ over the rule's domain.
    pub fn integrate(&self, mut f: impl FnMut(Vec3) -> f64) -> f64 {
        let dphi = TAU / self.n_phi as f64;
        let mut total = 0.0;
        for (&u, &w) in self.cos_theta.iter().zip(&self.weights) {
            let s = (1.0 - u * u).max(0.0).sqrt();
            let mut ring = 0.0;
            for j in 0..self.n_phi {
                let (sp, cp) = (j as f64 * dphi).sin_cos();
                ring += f(Vec3::new(s * cp, s * sp, u));
            }
            total += w * ring;
        }
        total * dphi
    }
}

/// Total radiated power P_rad = ∮ U dΩ, W.
pub fn radiated_power<R: Radiator + ?Sized>(src: &R) -> f64 {
    SphereQuadrature::for_radiator(src).integrate(|d| radiation_intensity(src, d))
}

/// Location and value of the maximum radiation intensity.
#[derive(Debug, Clone, Copy)]
pub struct PatternMaximum {
    pub direction: Direction,
    /// U_max, W/sr.
    pub intensity: f64,
}

/// Finds the global maximum of U: dense scan (about twice the quadrature density, poles
/// included) followed by Nelder-Mead refinement in (θ, φ).
pub fn find_maximum<R: Radiator + ?Sized>(src: &R) -> PatternMaximum {
    let l = band_limit(src);
    let n_theta = 2 * (l / 2 + 24);
    let n_phi = 2 * (l + 48);
    let theta_max = match src.domain() {
        Domain::FullSphere => PI,
        Domain::UpperHemisphere => 0.5 * PI,
    };
    let u = |t: f64, p: f64| radiation_intensity(src, Vec3::r_hat(t, p));

    let mut best = ([0.0, 0.0], u(0.0, 0.0));
    for i in 0..=n_theta {
        let t = theta_max * i as f64 / n_theta as f64;
        let ring = if i == 0 || (i == n_theta && theta_max == PI) {
            1
        } else {
            n_phi
        };
        for j in 0..ring {
            let p = TAU * j as f64 / n_phi as f64;
            let v = u(t, p);
            // Ties within round-off keep the first point (lowest θ, then lowest φ).
            if v > best.1 * (1.0 + 1e-12) {
                best = ([t, p], v);
            }
        }
    }

    let step = theta_max / n_theta as f64;
    let (x, v) = nelder_mead_max(|p| u(p[0], p[1]), best.0, step, 1e-11, 4000);
    // Keep the scan point unless the refinement really improves it: on flat ridges (e.g.
    // azimuthally symmetric patterns) this reports a round direction instead of one picked
    // by round-off.
    let (x, v) = if v > best.1 * (1.0 + 1e-13) {
        (x, v)
    } else {
        best
    };
    let mut r = Vec3::r_hat(x[0], x[1]);
    // Between mirror-image maxima (planar arrays, symmetric elements) prefer the upper one.
    let mirror = Vec3::new(r.x, r.y, -r.z);
    if r.z < 0.0 && radiation_intensity(src, mirror) >= v * (1.0 - 1e-12) {
        r = mirror;
    }
    PatternMaximum {
        direction: Direction::from_vector(r),
        intensity: v,
    }
}

/// Radiated power, maximum and directivity of a radiator.
#[derive(Debug, Clone, Copy)]
pub struct DirectivityReport {
    /// P_rad, W.
    pub radiated_power: f64,
    pub maximum: PatternMaximum,
    /// Maximum directivity D = 4π U_max / P_rad (linear).
    pub directivity: f64,
}

impl DirectivityReport {
    /// Maximum directivity in dBi.
    pub fn directivity_dbi(&self) -> f64 {
        10.0 * self.directivity.log10()
    }

    /// Directivity (linear) for a given radiation intensity U.
    pub fn directivity_for(&self, intensity: f64) -> f64 {
        2.0 * TAU * intensity / self.radiated_power
    }
}

/// Computes radiated power, pattern maximum and maximum directivity.
pub fn directivity_report<R: Radiator + ?Sized>(src: &R) -> DirectivityReport {
    let radiated_power = radiated_power(src);
    let maximum = find_maximum(src);
    DirectivityReport {
        radiated_power,
        maximum,
        directivity: 2.0 * TAU * maximum.intensity / radiated_power,
    }
}
