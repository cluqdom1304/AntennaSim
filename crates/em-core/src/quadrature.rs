//! Numerical quadrature.
//!
//! - [`GaussLegendre`]: Gauss-Legendre rule of arbitrary order (nodes by Newton's method
//!   on Pₙ from an asymptotic initial guess). Exact for polynomials of degree ≤ 2n−1.
//! - [`integrate_adaptive`]: adaptive Gauss-Kronrod 7-15 by bisection (QUADPACK QAG style),
//!   with error estimation. Handles integrable endpoint singularities, since it never
//!   evaluates at the endpoints.
//!
//! Both are generic over the integrated type (`f64`, [`C64`], [`CVec3`]).

use std::collections::BinaryHeap;
use std::ops::{AddAssign, Mul, Sub};

use crate::complex::{C64, CVec3};

/// A type that can be integrated: it adds, scales by reals and has a magnitude.
pub trait Integrand:
    Copy + Default + AddAssign + Sub<Output = Self> + Mul<f64, Output = Self>
{
    /// Magnitude used to estimate errors.
    fn magnitude(&self) -> f64;
}

impl Integrand for f64 {
    #[inline]
    fn magnitude(&self) -> f64 {
        self.abs()
    }
}

impl Integrand for C64 {
    #[inline]
    fn magnitude(&self) -> f64 {
        self.norm()
    }
}

impl Integrand for CVec3 {
    #[inline]
    fn magnitude(&self) -> f64 {
        self.norm()
    }
}

/// `n`-point Gauss-Legendre rule on [−1, 1].
#[derive(Debug, Clone)]
pub struct GaussLegendre {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl GaussLegendre {
    /// Builds the `n`-point rule (`n ≥ 1`).
    ///
    /// Nodes are found by Newton's method on Pₙ(x) starting from Tricomi's approximation;
    /// weights from wᵢ = 2 / ((1 − xᵢ²) Pₙ'(xᵢ)²). Nodes in increasing order.
    pub fn new(n: usize) -> Self {
        assert!(n >= 1, "Gauss-Legendre needs at least one point");
        let mut nodes = vec![0.0; n];
        let mut weights = vec![0.0; n];
        let nf = n as f64;
        let m = n.div_ceil(2);
        for i in 0..m {
            // i-th root (from x = 1 towards 0); Tricomi's estimate.
            let k = i as f64 + 1.0;
            let theta = std::f64::consts::PI * (k - 0.25) / (nf + 0.5);
            let mut x = (1.0 - (nf - 1.0) / (8.0 * nf * nf * nf)) * theta.cos();
            let mut dp = 0.0;
            for _ in 0..100 {
                let (p, d) = legendre_and_derivative(n, x);
                dp = d;
                let dx = p / d;
                x -= dx;
                if dx.abs() <= 1e-16 * x.abs().max(1e-300) {
                    break;
                }
            }
            // Recompute the derivative at the final root.
            let (_, d) = legendre_and_derivative(n, x);
            if d.is_finite() {
                dp = d;
            }
            let w = 2.0 / ((1.0 - x * x) * dp * dp);
            nodes[n - 1 - i] = x;
            nodes[i] = -x;
            weights[n - 1 - i] = w;
            weights[i] = w;
        }
        if n % 2 == 1 {
            nodes[n / 2] = 0.0;
        }
        Self { nodes, weights }
    }

    /// Number of points.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Always false: a rule has at least one point.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Nodes in [−1, 1], in increasing order.
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Weights associated with [`Self::nodes`].
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Integral of `f` over [a, b].
    pub fn integrate<T: Integrand>(&self, a: f64, b: f64, mut f: impl FnMut(f64) -> T) -> T {
        let half = 0.5 * (b - a);
        let mid = 0.5 * (b + a);
        let mut acc = T::default();
        for (&x, &w) in self.nodes.iter().zip(&self.weights) {
            acc += f(mid + half * x) * w;
        }
        acc * half
    }
}

/// Pₙ(x) and Pₙ'(x) by Bonnet's recurrence.
fn legendre_and_derivative(n: usize, x: f64) -> (f64, f64) {
    let mut p0 = 1.0;
    let mut p1 = x;
    if n == 0 {
        return (1.0, 0.0);
    }
    for k in 2..=n {
        let kf = k as f64;
        let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
        p0 = p1;
        p1 = p2;
    }
    let nf = n as f64;
    let dp = nf * (x * p1 - p0) / (x * x - 1.0);
    (p1, dp)
}

// Gauss-Kronrod 7-15 (QUADPACK, qk15). Kronrod nodes in decreasing order from 1;
// those with odd index are the 7-point Gauss nodes.
const XGK: [f64; 8] = [
    0.991_455_371_120_812_639_206_854_697_526_329,
    0.949_107_912_342_758_524_526_189_684_047_851,
    0.864_864_423_359_769_072_789_712_788_640_926,
    0.741_531_185_599_394_439_863_864_773_280_788,
    0.586_087_235_467_691_130_294_144_845_693_013,
    0.405_845_151_377_397_166_906_606_412_076_961,
    0.207_784_955_007_898_467_600_689_403_773_245,
    0.000_000_000_000_000_000_000_000_000_000_000,
];
const WGK: [f64; 8] = [
    0.022_935_322_010_529_224_963_732_008_058_970,
    0.063_092_092_629_978_553_290_700_663_189_204,
    0.104_790_010_322_250_183_839_876_322_541_518,
    0.140_653_259_715_525_918_745_189_590_510_238,
    0.169_004_726_639_267_902_826_583_426_598_550,
    0.190_350_578_064_785_409_913_256_402_421_014,
    0.204_432_940_075_298_892_414_161_999_234_649,
    0.209_482_141_084_727_828_012_999_174_891_714,
];
const WG: [f64; 4] = [
    0.129_484_966_168_869_693_270_611_432_679_082,
    0.279_705_391_489_276_667_901_467_771_423_780,
    0.381_830_050_505_118_944_950_369_775_488_975,
    0.417_959_183_673_469_387_755_102_040_816_327,
];

/// One Gauss-Kronrod 7-15 application on [a, b]: (Kronrod value, error estimate).
fn gk15<T: Integrand>(a: f64, b: f64, f: &mut impl FnMut(f64) -> T) -> (T, f64) {
    let half = 0.5 * (b - a);
    let mid = 0.5 * (a + b);
    let fc = f(mid);
    let mut kronrod = fc * WGK[7];
    let mut gauss = fc * WG[3];
    for j in 0..7 {
        let dx = half * XGK[j];
        let s = f(mid - dx);
        let t = f(mid + dx);
        let mut sum = s;
        sum += t;
        kronrod += sum * WGK[j];
        if j % 2 == 1 {
            gauss += sum * WG[j / 2];
        }
    }
    let k = kronrod * half;
    let g = gauss * half;
    (k, (k - g).magnitude())
}

/// Result of an adaptive integration.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveResult<T> {
    /// Estimated value of the integral.
    pub value: T,
    /// (Conservative) estimate of the absolute error.
    pub error: f64,
    /// Integrand evaluations.
    pub evaluations: usize,
    /// `true` if the requested tolerance was reached.
    pub converged: bool,
}

#[derive(Debug)]
struct Interval<T> {
    a: f64,
    b: f64,
    value: T,
    error: f64,
}

impl<T> PartialEq for Interval<T> {
    fn eq(&self, o: &Self) -> bool {
        self.error == o.error
    }
}
impl<T> Eq for Interval<T> {}
impl<T> PartialOrd for Interval<T> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl<T> Ord for Interval<T> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.error.total_cmp(&o.error)
    }
}

/// Adaptive Gauss-Kronrod 7-15 integration of `f` over [a, b].
///
/// Always bisects the subinterval with the largest error until the total error is
/// ≤ max(`abs_tol`, `rel_tol`·|I|) or `max_intervals` subintervals have been used.
pub fn integrate_adaptive<T: Integrand>(
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    max_intervals: usize,
    mut f: impl FnMut(f64) -> T,
) -> AdaptiveResult<T> {
    let (value, error) = gk15(a, b, &mut f);
    let mut evaluations = 15;
    let mut heap = BinaryHeap::new();
    heap.push(Interval { a, b, value, error });
    let mut total = value;
    let mut total_err = error;

    loop {
        let tol = abs_tol.max(rel_tol * total.magnitude());
        if total_err <= tol {
            return AdaptiveResult {
                value: total,
                error: total_err,
                evaluations,
                converged: true,
            };
        }
        if heap.len() >= max_intervals {
            return AdaptiveResult {
                value: total,
                error: total_err,
                evaluations,
                converged: false,
            };
        }
        let worst = heap.pop().expect("the heap is never empty");
        let m = 0.5 * (worst.a + worst.b);
        if m <= worst.a || m >= worst.b {
            // Interval can no longer be split in f64.
            heap.push(worst);
            return AdaptiveResult {
                value: total,
                error: total_err,
                evaluations,
                converged: false,
            };
        }
        let (v1, e1) = gk15(worst.a, m, &mut f);
        let (v2, e2) = gk15(m, worst.b, &mut f);
        evaluations += 30;
        heap.push(Interval {
            a: worst.a,
            b: m,
            value: v1,
            error: e1,
        });
        heap.push(Interval {
            a: m,
            b: worst.b,
            value: v2,
            error: e2,
        });
        // Recomputing the sums from scratch avoids accumulating round-off.
        total = T::default();
        total_err = 0.0;
        for iv in &heap {
            total += iv.value;
            total_err += iv.error;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kronrod_weights_sum_to_two() {
        let s: f64 = WGK[7] + 2.0 * WGK[..7].iter().sum::<f64>();
        assert!((s - 2.0).abs() < 1e-15);
        let g: f64 = WG[3] + 2.0 * WG[..3].iter().sum::<f64>();
        assert!((g - 2.0).abs() < 1e-15);
    }
}
