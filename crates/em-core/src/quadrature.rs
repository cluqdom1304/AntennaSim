//! Cuadraturas numéricas.
//!
//! - [`GaussLegendre`]: regla de Gauss-Legendre de orden arbitrario (nodos por Newton
//!   sobre Pₙ con estimación inicial asintótica). Exacta para polinomios de grado ≤ 2n−1.
//! - [`integrate_adaptive`]: Gauss-Kronrod 7-15 adaptativo por bisección (estilo QUADPACK
//!   QAG), con estimación del error. Admite integrandos con singularidades integrables
//!   en los extremos, porque nunca evalúa en ellos.
//!
//! Ambas son genéricas sobre el tipo integrado (`f64`, [`C64`], [`CVec3`]).

use std::collections::BinaryHeap;
use std::ops::{AddAssign, Mul, Sub};

use crate::complex::{C64, CVec3};

/// Tipo que se puede integrar: suma, escala por reales y tiene magnitud.
pub trait Integrand:
    Copy + Default + AddAssign + Sub<Output = Self> + Mul<f64, Output = Self>
{
    /// Magnitud usada para estimar errores.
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

/// Regla de Gauss-Legendre de `n` puntos en [−1, 1].
#[derive(Debug, Clone)]
pub struct GaussLegendre {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}

impl GaussLegendre {
    /// Construye la regla de `n` puntos (`n ≥ 1`).
    ///
    /// Los nodos se obtienen por Newton sobre Pₙ(x) a partir de la aproximación de
    /// Tricomi; los pesos, de wᵢ = 2 / ((1 − xᵢ²) Pₙ'(xᵢ)²). Nodos en orden creciente.
    pub fn new(n: usize) -> Self {
        assert!(n >= 1, "Gauss-Legendre necesita al menos un punto");
        let mut nodes = vec![0.0; n];
        let mut weights = vec![0.0; n];
        let nf = n as f64;
        let m = n.div_ceil(2);
        for i in 0..m {
            // Raíz i-ésima (desde x = 1 hacia 0); estimación de Tricomi.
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
            // Recalcular la derivada en la raíz final.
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

    /// Número de puntos.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Siempre falso: una regla tiene al menos un punto.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Nodos en [−1, 1], en orden creciente.
    pub fn nodes(&self) -> &[f64] {
        &self.nodes
    }

    /// Pesos asociados a [`Self::nodes`].
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Integral de `f` en [a, b].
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

/// Pₙ(x) y Pₙ'(x) por la recurrencia de Bonnet.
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

// Gauss-Kronrod 7-15 (QUADPACK, qk15). Nodos de Kronrod en orden decreciente desde 1;
// los de índice impar son los nodos de Gauss de 7 puntos.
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

/// Una aplicación de Gauss-Kronrod 7-15 en [a, b]: (valor de Kronrod, estimación de error).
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

/// Resultado de una integración adaptativa.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveResult<T> {
    /// Valor estimado de la integral.
    pub value: T,
    /// Estimación (conservadora) del error absoluto.
    pub error: f64,
    /// Evaluaciones del integrando.
    pub evaluations: usize,
    /// `true` si se alcanzó la tolerancia pedida.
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

/// Integración adaptativa Gauss-Kronrod 7-15 de `f` en [a, b].
///
/// Divide siempre el subintervalo con mayor error hasta que el error total sea
/// ≤ max(`abs_tol`, `rel_tol`·|I|) o se agoten `max_intervals` subintervalos.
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
        let worst = heap.pop().expect("el montículo nunca está vacío");
        let m = 0.5 * (worst.a + worst.b);
        if m <= worst.a || m >= worst.b {
            // Intervalo ya no divisible en f64.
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
        // Recalcular sumas desde cero evita acumular errores de redondeo.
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
