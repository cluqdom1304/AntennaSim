//! Funciones de Bessel de orden 0 y 1 con argumento complejo.
//!
//! Método por regiones de |z|:
//!
//! | Región          | J₀, J₁                                    | Y₀, Y₁                         |
//! |-----------------|-------------------------------------------|--------------------------------|
//! | `|z| ≤ 2`       | Serie de potencias                        | Serie (A&S 9.1.11)             |
//! | `2 < |z| < 25`  | Recurrencia hacia atrás de Miller         | Series de Neumann (A&S 9.1.88) |
//! | `|z| ≥ 25`      | Desarrollo asintótico de Hankel (9.2.5)   | Ídem (9.2.6) + reflexión        |
//!
//! En Miller, la normalización usa e^{∓jz} = J₀ + 2 Σ (∓j)ᵏ Jₖ eligiendo el signo para
//! que el término de normalización crezca como las propias Jₖ: así no hay cancelación
//! ni con argumento real ni con argumento casi imaginario.
//!
//! Todas usan la rama principal (corte en el semieje real negativo; en el corte se toma
//! el valor del lado Im z = +0).
//!
//! Las versiones escaladas [`bessel_i0e`] e [`bessel_i1e`] devuelven Iₙ(z)·e^{−|Re z|} y no
//! desbordan para |Re z| grande; son las que necesita la impedancia interna de un hilo con
//! efecto pelicular, `Z' = γ/(2πaσ) · I₀(γa)/I₁(γa)`.

use std::f64::consts::{FRAC_2_PI, PI};

use crate::complex::C64;
use crate::constants::EULER_GAMMA;

/// Radio a partir del cual se usa el desarrollo asintótico.
const ASYMPTOTIC_RADIUS: f64 = 25.0;
/// Radio hasta el que se usa la serie de potencias.
const SERIES_RADIUS: f64 = 2.0;

const I: C64 = C64::new(0.0, 1.0);

/// J₀, J₁, Y₀ e Y₁ en un mismo punto.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BesselJY01 {
    pub j0: C64,
    pub j1: C64,
    pub y0: C64,
    pub y1: C64,
}

/// Calcula J₀(z), J₁(z), Y₀(z), Y₁(z) a la vez (comparten casi todo el trabajo).
///
/// En z = 0, Y₀ e Y₁ no están definidas y se devuelven como NaN.
pub fn bessel_jy01(z: C64) -> BesselJY01 {
    let r = z.norm();
    if r == 0.0 {
        let nan = C64::new(f64::NAN, f64::NAN);
        return BesselJY01 {
            j0: C64::ONE,
            j1: C64::ZERO,
            y0: nan,
            y1: nan,
        };
    }
    let mut v = if r <= SERIES_RADIUS {
        series(z)
    } else if r < ASYMPTOTIC_RADIUS {
        miller_neumann(z)
    } else {
        asymptotic_with_reflection(z)
    };
    if z.im == 0.0 && z.re > 0.0 {
        // En el semieje real positivo las cuatro funciones son exactamente reales; se
        // elimina el residuo de redondeo de la aritmética compleja.
        for c in [&mut v.j0, &mut v.j1, &mut v.y0, &mut v.y1] {
            c.im = 0.0;
        }
    }
    v
}

/// J₀(z).
pub fn bessel_j0(z: C64) -> C64 {
    bessel_jy01(z).j0
}

/// J₁(z).
pub fn bessel_j1(z: C64) -> C64 {
    bessel_jy01(z).j1
}

/// Y₀(z), rama principal.
pub fn bessel_y0(z: C64) -> C64 {
    bessel_jy01(z).y0
}

/// Y₁(z), rama principal.
pub fn bessel_y1(z: C64) -> C64 {
    bessel_jy01(z).y1
}

/// I₀(z) = J₀(jz).
pub fn bessel_i0(z: C64) -> C64 {
    bessel_i0e(z) * exp_abs_re(z)
}

/// I₁(z) = −j·J₁(jz).
pub fn bessel_i1(z: C64) -> C64 {
    bessel_i1e(z) * exp_abs_re(z)
}

/// I₀(z)·e^{−|Re z|} (escalada, no desborda).
pub fn bessel_i0e(z: C64) -> C64 {
    bessel_ie(0, z)
}

/// I₁(z)·e^{−|Re z|} (escalada, no desborda).
pub fn bessel_i1e(z: C64) -> C64 {
    bessel_ie(1, z)
}

/// Cociente I₀(z)/I₁(z), estable para |z| grande (efecto pelicular).
pub fn bessel_i0_over_i1(z: C64) -> C64 {
    bessel_i0e(z) / bessel_i1e(z)
}

#[inline]
fn exp_abs_re(z: C64) -> f64 {
    z.re.abs().exp()
}

fn bessel_ie(n: u32, z: C64) -> C64 {
    debug_assert!(n <= 1);
    if z.norm() < ASYMPTOTIC_RADIUS {
        let jy = bessel_jy01(I * z);
        let v = if n == 0 { jy.j0 } else { -I * jy.j1 };
        return v * (-z.re.abs()).exp();
    }
    // Reflexión a Re z ≥ 0: Iₙ(−z) = (−1)ⁿ Iₙ(z).
    let (w, sign) = if z.re < 0.0 {
        (-z, if n == 0 { 1.0 } else { -1.0 })
    } else {
        (z, 1.0)
    };
    // Simetría conjugada a Im w ≥ 0: Iₙ(w̄) = conj(Iₙ(w)).
    let conj = w.im < 0.0;
    let w = if conj { w.conj() } else { w };
    // DLMF 10.40.5 (válido para −π/2 < ph w < 3π/2), multiplicado por e^{−Re w}:
    // Iₙ(w)e^{−Re w} = [e^{j Im w} Σ (−1)ᵏaₖ/wᵏ + e^{−2Re w} e^{−j Im w} e^{j(n+½)π} Σ aₖ/wᵏ] / √(2πw)
    let (alt, plain) = hankel_sums(n, w);
    let dominant = C64::from_polar(1.0, w.im) * alt;
    let phase = (n as f64 + 0.5) * PI - w.im;
    let recessive = C64::from_polar((-2.0 * w.re).exp(), phase) * plain;
    let v = (dominant + recessive) / (2.0 * PI * w).sqrt() * sign;
    if conj { v.conj() } else { v }
}

/// Σ (−1)ᵏ aₖ(n)/wᵏ y Σ aₖ(n)/wᵏ con truncamiento óptimo (DLMF 10.17.1).
fn hankel_sums(n: u32, w: C64) -> (C64, C64) {
    let mu = 4.0 * (n * n) as f64;
    let inv = w.inv();
    let mut term = C64::ONE; // aₖ / wᵏ
    let mut alt = C64::ONE;
    let mut plain = C64::ONE;
    let mut last = f64::INFINITY;
    for k in 1..200 {
        let kf = k as f64;
        let odd = 2.0 * kf - 1.0;
        term = term * inv * ((mu - odd * odd) / (8.0 * kf));
        let mag = term.norm();
        if mag >= last || mag < 1e-18 {
            break;
        }
        last = mag;
        if k % 2 == 0 {
            alt += term;
        } else {
            alt -= term;
        }
        plain += term;
    }
    (alt, plain)
}

/// Serie de potencias (|z| pequeño).
fn series(z: C64) -> BesselJY01 {
    let q = -(z * z) * 0.25; // −z²/4
    let half = z * 0.5;
    // J₀ = Σ qᵏ/(k!)²; J₁ = (z/2) Σ qᵏ/(k!(k+1)!)
    // Y₀ = (2/π)[L·J₀ − Σ Hₖ qᵏ/(k!)²]
    // Y₁ = −2/(πz) + (2/π)L·J₁ − (z/2π) Σ (Hₖ + Hₖ₊₁) qᵏ/(k!(k+1)!)
    let mut t0 = C64::ONE; // qᵏ/(k!)²
    let mut t1 = C64::ONE; // qᵏ/(k!(k+1)!)
    let mut s_j0 = C64::ONE;
    let mut s_j1 = C64::ONE;
    let mut s_y0 = C64::ZERO;
    let mut s_y1 = C64::ONE; // k = 0: H₀ + H₁ = 1
    let mut h = 0.0; // Hₖ
    for k in 1..60 {
        let kf = k as f64;
        h += 1.0 / kf;
        let h_next = h + 1.0 / (kf + 1.0);
        t0 = t0 * q / (kf * kf);
        t1 = t1 * q / (kf * (kf + 1.0));
        s_j0 += t0;
        s_j1 += t1;
        s_y0 += t0 * h;
        s_y1 += t1 * (h + h_next);
        if t0.norm() < 1e-18 * s_j0.norm().max(1e-300) && t1.norm() < 1e-18 {
            break;
        }
    }
    let j0 = s_j0;
    let j1 = half * s_j1;
    let l = (half).ln() + EULER_GAMMA;
    let y0 = (l * j0 - s_y0) * FRAC_2_PI;
    let y1 = -FRAC_2_PI / z + l * j1 * FRAC_2_PI - z / (2.0 * PI) * s_y1;
    BesselJY01 { j0, j1, y0, y1 }
}

/// Recurrencia hacia atrás de Miller con normalización exponencial y series de Neumann.
fn miller_neumann(z: C64) -> BesselJY01 {
    let r = z.norm();
    // Orden inicial: holgado respecto a |z| para que J_N/J₀ sea despreciable.
    let mut n_start = (r + 40.0 + 2.5 * r.sqrt()).ceil() as usize;
    n_start += n_start % 2;
    // Signo de normalización: e^{s z} = J₀ + 2 Σ sᵏ Jₖ, con s = −j si Im z ≥ 0, s = +j si no.
    let s = if z.im >= 0.0 { -I } else { I };
    let two_over_z = 2.0 / z;

    // Valores sin normalizar f_k ∝ J_k. Se guardan los necesarios en un vector.
    let mut f = vec![C64::ZERO; n_start + 2];
    f[n_start + 1] = C64::ZERO;
    f[n_start] = C64::new(1e-30, 0.0);
    for k in (1..=n_start).rev() {
        f[k - 1] = two_over_z * (k as f64) * f[k] - f[k + 1];
        if f[k - 1].norm() > 1e200 {
            // Reescalado para evitar desbordamiento en |z| pequeño.
            for v in f[k - 1..].iter_mut() {
                *v *= 1e-200;
            }
        }
    }

    // Normalización.
    let mut norm_sum = f[0];
    let mut sk = C64::ONE;
    for v in &f[1..=n_start] {
        sk *= s;
        norm_sum += *v * sk * 2.0;
    }
    let scale = (s * z).exp() / norm_sum;

    // Series de Neumann (sin normalizar todavía):
    //   S₀ = Σ_{k≥1} (−1)ᵏ f_{2k}/k
    //   S₁ = Σ_{k≥1} (−1)ᵏ (f_{2k−1} − f_{2k+1})/k
    let mut s0 = C64::ZERO;
    let mut s1 = C64::ZERO;
    let mut sign = -1.0;
    let mut k = 1;
    while 2 * k < n_start {
        let kf = k as f64;
        s0 += f[2 * k] * (sign / kf);
        s1 += (f[2 * k - 1] - f[2 * k + 1]) * (sign / kf);
        sign = -sign;
        k += 1;
    }

    let j0 = f[0] * scale;
    let j1 = f[1] * scale;
    let l = (z * 0.5).ln() + EULER_GAMMA;
    // A&S 9.1.88: (π/2)Y₀ = L·J₀ − 2 Σ (−1)ᵏ J₂ₖ/k
    let y0 = (l * j0 - s0 * scale * 2.0) * FRAC_2_PI;
    // Derivando: Y₁ = −Y₀' = −2/(πz)·J₀ + (2/π)L·J₁ + (2/π) Σ (−1)ᵏ (J₂ₖ₋₁ − J₂ₖ₊₁)/k
    let y1 = -FRAC_2_PI / z * j0 + (l * j1 + s1 * scale) * FRAC_2_PI;
    BesselJY01 { j0, j1, y0, y1 }
}

/// Hankel asintótico para Re z ≥ 0, con reflexión al semiplano izquierdo.
fn asymptotic_with_reflection(z: C64) -> BesselJY01 {
    if z.re >= 0.0 {
        return asymptotic(z);
    }
    // z = w·e^{±jπ}, w = −z con Re w > 0.
    let w = -z;
    let a = asymptotic(w);
    // A&S 9.1.35/9.1.36: Jₙ(we^{jmπ}) = (−1)ⁿJₙ(w);
    // Yₙ(we^{jmπ}) = (−1)ⁿ[Yₙ(w) + 2jm·Jₙ(w)], m = +1 si Im z ≥ 0, −1 si no.
    let m = if z.im >= 0.0 { 1.0 } else { -1.0 };
    let tj = I * (2.0 * m);
    BesselJY01 {
        j0: a.j0,
        j1: -a.j1,
        y0: a.y0 + tj * a.j0,
        y1: -(a.y1 + tj * a.j1),
    }
}

/// A&S 9.2.5–9.2.6 con P y Q de 9.2.9–9.2.10.
fn asymptotic(z: C64) -> BesselJY01 {
    let amp = (FRAC_2_PI / z).sqrt();
    let (j0, y0) = asymptotic_order(0, z, amp);
    let (j1, y1) = asymptotic_order(1, z, amp);
    BesselJY01 { j0, j1, y0, y1 }
}

fn asymptotic_order(n: u32, z: C64, amp: C64) -> (C64, C64) {
    let mu = 4.0 * (n * n) as f64;
    let inv = z.inv();
    // aₖ/zᵏ; P suma los pares con signo alterno, Q los impares.
    let mut term = C64::ONE;
    let mut p = C64::ONE;
    let mut q = C64::ZERO;
    let mut last = f64::INFINITY;
    for k in 1..200 {
        let kf = k as f64;
        let odd = 2.0 * kf - 1.0;
        term = term * inv * ((mu - odd * odd) / (8.0 * kf));
        let mag = term.norm();
        if mag >= last || mag < 1e-18 {
            break;
        }
        last = mag;
        // P = Σ (−1)ᵏ a₂ₖ/z²ᵏ ; Q = Σ (−1)ᵏ a₂ₖ₊₁/z²ᵏ⁺¹
        match k % 4 {
            0 => p += term,
            1 => q += term,
            2 => p -= term,
            _ => q -= term,
        }
    }
    let chi = z - (n as f64 * 0.5 + 0.25) * PI;
    let (c, s) = (chi.cos(), chi.sin());
    let j = amp * (p * c - q * s);
    let y = amp * (p * s + q * c);
    (j, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: C64, b: C64, tol: f64) -> bool {
        (a - b).norm() <= tol * b.norm().max(1.0)
    }

    #[test]
    fn regions_agree_at_boundaries() {
        // Continuidad entre métodos en las fronteras entre regiones.
        for k in 0..16 {
            let ang = k as f64 * PI / 8.0 + 0.1;
            for &rad in &[SERIES_RADIUS, ASYMPTOTIC_RADIUS] {
                let z = C64::from_polar(rad, ang);
                let a = if rad == SERIES_RADIUS {
                    series(z)
                } else {
                    asymptotic_with_reflection(z)
                };
                let b = miller_neumann(z);
                let tol = 1e-12 * (z.im.abs()).exp();
                for (x, y) in [(a.j0, b.j0), (a.j1, b.j1), (a.y0, b.y0), (a.y1, b.y1)] {
                    assert!(close(x, y, tol), "z={z}: {x} vs {y}");
                }
            }
        }
    }
}
