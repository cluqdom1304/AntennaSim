//! # em-arrays
//!
//! Antenna arrays by pattern multiplication: N identical, identically oriented elements at
//! positions **r**ₙ with complex excitations wₙ radiate
//!
//! **F**(r̂) = **F**_element(r̂) · AF(r̂),  AF(r̂) = Σₙ wₙ e^{jk r̂·**r**ₙ}.
//!
//! The currents are imposed (each element is driven with exactly wₙ times the element's
//! reference current): mutual coupling changes the input impedances, which
//! `em_analytic::induced_emf` computes, but not the pattern for given currents.
//!
//! - [`ArrayFactor`]: positions, weights and evaluation of AF.
//! - [`layout`]: linear and rectangular grids; [`excitation`]: progressive phase and
//!   beam steering.
//! - [`PhasedArray`]: element × array factor, a [`Radiator`].
//! - [`isotropic_directivity`]: closed-form directivity of an array of isotropic sources,
//!   used as an independent reference.

use em_core::{C64, CVec3, Vec3, constants::wavenumber};
use em_post::{Domain, Radiator};

pub mod excitation;
pub mod layout;

/// Array factor: element positions (m) and complex excitations.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrayFactor {
    frequency: f64,
    positions: Vec<Vec3>,
    weights: Vec<C64>,
}

impl ArrayFactor {
    /// Array factor with the given positions and weights (same length, not empty).
    pub fn new(frequency: f64, positions: Vec<Vec3>, weights: Vec<C64>) -> Self {
        assert_eq!(positions.len(), weights.len(), "one weight per element");
        assert!(!positions.is_empty(), "an array needs at least one element");
        Self {
            frequency,
            positions,
            weights,
        }
    }

    /// Uniform excitation (all weights 1).
    pub fn uniform(frequency: f64, positions: Vec<Vec3>) -> Self {
        let n = positions.len();
        Self::new(frequency, positions, vec![C64::new(1.0, 0.0); n])
    }

    pub fn frequency(&self) -> f64 {
        self.frequency
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    pub fn weights(&self) -> &[C64] {
        &self.weights
    }

    pub fn set_weights(&mut self, weights: Vec<C64>) {
        assert_eq!(
            weights.len(),
            self.positions.len(),
            "one weight per element"
        );
        self.weights = weights;
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Always false: an array has at least one element.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// AF(r̂) = Σ wₙ e^{jk r̂·**r**ₙ}.
    pub fn value(&self, r_hat: Vec3) -> C64 {
        let k = wavenumber(self.frequency);
        self.positions
            .iter()
            .zip(&self.weights)
            .map(|(p, w)| w * C64::from_polar(1.0, k * r_hat.dot(*p)))
            .sum()
    }

    /// Largest distance from the origin to an element, m.
    pub fn extent(&self) -> f64 {
        self.positions.iter().map(|p| p.norm()).fold(0.0, f64::max)
    }
}

/// Array of identical elements: pattern multiplication.
///
/// The element must be centred at the origin; the array factor places the copies.
#[derive(Debug, Clone)]
pub struct PhasedArray<E> {
    pub element: E,
    pub factor: ArrayFactor,
}

impl<E: Radiator> PhasedArray<E> {
    pub fn new(element: E, factor: ArrayFactor) -> Self {
        assert!(
            (element.frequency() - factor.frequency()).abs() <= 1e-12 * factor.frequency(),
            "element and array factor must share the frequency"
        );
        Self { element, factor }
    }
}

impl<E: Radiator> Radiator for PhasedArray<E> {
    fn frequency(&self) -> f64 {
        self.factor.frequency
    }

    fn far_field(&self, r_hat: Vec3) -> CVec3 {
        self.element.far_field(r_hat) * self.factor.value(r_hat)
    }

    fn extent(&self) -> f64 {
        self.element.extent() + self.factor.extent()
    }

    fn domain(&self) -> Domain {
        self.element.domain()
    }
}

/// Directivity of an array of isotropic sources in direction `r_hat`, in closed form:
///
/// D(r̂) = |AF(r̂)|² / Σₘₙ wₘ wₙ* sinc(k |**r**ₘ − **r**ₙ|),
///
/// which follows from ∮ e^{jk r̂·**d**} dΩ = 4π sin(kd)/(kd). It does not use any sphere
/// quadrature, so it is an independent check of [`em_post::directivity_report`].
pub fn isotropic_directivity(af: &ArrayFactor, r_hat: Vec3) -> f64 {
    let k = wavenumber(af.frequency);
    let mut denom = 0.0;
    for (pm, wm) in af.positions.iter().zip(&af.weights) {
        for (pn, wn) in af.positions.iter().zip(&af.weights) {
            let x = k * (*pm - *pn).norm();
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            denom += (wm * wn.conj()).re * sinc;
        }
    }
    af.value(r_hat).norm_sqr() / denom
}
