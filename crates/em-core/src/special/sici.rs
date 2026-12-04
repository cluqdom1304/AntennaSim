//! Sine and cosine integrals (A&S ch. 5):
//!
//! - Si(x)  = ∫₀ˣ sin t / t dt
//! - Ci(x)  = γ + ln x + ∫₀ˣ (cos t − 1)/t dt
//! - Cin(x) = ∫₀ˣ (1 − cos t)/t dt = γ + ln x − Ci(x)
//!
//! Cin is the one that appears in classical dipole theory (e.g. R_r = η/(4π)·Cin(2π) for
//! the λ/2 dipole) and, being entire, lacks the logarithmic singularity of Ci.
//!
//! Method: power series for |x| ≤ 2 and the continued fraction of E₁(jx) (modified Lentz)
//! for |x| > 2, using E₁(jx) = −Ci(x) + j(Si(x) − π/2). Cin uses its own series up to
//! |x| ≤ 4 and γ + ln x − Ci(x) beyond.

use std::f64::consts::FRAC_PI_2;

use crate::complex::C64;
use crate::constants::EULER_GAMMA;

const SERIES_LIMIT: f64 = 2.0;
const CIN_SERIES_LIMIT: f64 = 4.0;

/// Si, Ci and Cin evaluated together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiCi {
    pub si: f64,
    /// NaN if x ≤ 0 (Ci is real only for x > 0).
    pub ci: f64,
    pub cin: f64,
}

/// Computes Si(x), Ci(x) and Cin(x).
pub fn sici(x: f64) -> SiCi {
    let ax = x.abs();
    let (si_abs, ci, cin) = if ax == 0.0 {
        (0.0, f64::NEG_INFINITY, 0.0)
    } else if ax <= SERIES_LIMIT {
        let (s, c) = series(ax);
        (s, EULER_GAMMA + ax.ln() - c, c)
    } else if ax <= CIN_SERIES_LIMIT {
        // The Cin series does not cancel up to x ≈ 4; γ + ln x − Ci does, near x = 2.
        let (s, c) = continued_fraction(ax);
        (s, c, series(ax).1)
    } else {
        let (s, c) = continued_fraction(ax);
        (s, c, EULER_GAMMA + ax.ln() - c)
    };
    SiCi {
        si: si_abs.copysign(x),
        ci: if x > 0.0 {
            ci
        } else if x == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        },
        cin,
    }
}

/// Sine integral Si(x).
pub fn si(x: f64) -> f64 {
    sici(x).si
}

/// Cosine integral Ci(x), x > 0.
pub fn ci(x: f64) -> f64 {
    sici(x).ci
}

/// Cin(x) = ∫₀ˣ (1 − cos t)/t dt (even, entire function).
pub fn cin(x: f64) -> f64 {
    sici(x).cin
}

/// Series: Si = Σ (−1)ᵏ x²ᵏ⁺¹/((2k+1)(2k+1)!), Cin = Σ_{k≥1} (−1)ᵏ⁺¹ x²ᵏ/(2k·(2k)!).
fn series(x: f64) -> (f64, f64) {
    let x2 = x * x;
    let mut fact_s = x; // x^{2k+1}/(2k+1)!
    let mut fact_c = 1.0; // x^{2k}/(2k)!
    let mut si = x;
    let mut cin = 0.0;
    for k in 1..40 {
        let kf = k as f64;
        fact_c *= -x2 / ((2.0 * kf - 1.0) * (2.0 * kf));
        fact_s *= -x2 / ((2.0 * kf) * (2.0 * kf + 1.0));
        let tc = -fact_c / (2.0 * kf);
        let ts = fact_s / (2.0 * kf + 1.0);
        cin += tc;
        si += ts;
        if ts.abs() < 1e-17 * si.abs() && tc.abs() < 1e-17 * cin.abs() {
            break;
        }
    }
    (si, cin)
}

/// Continued fraction for e^{z}E₁(z) with z = jx (modified Lentz). Returns (Si, Ci).
fn continued_fraction(x: f64) -> (f64, f64) {
    const TINY: f64 = 1e-300;
    let mut b = C64::new(1.0, x);
    let mut c = C64::new(1.0 / TINY, 0.0);
    let mut d = b.inv();
    let mut h = d;
    for i in 2..1000 {
        let a = -(((i - 1) * (i - 1)) as f64);
        b += 2.0;
        d = (d * a + b).inv();
        c = b + c.inv() * a;
        let del = c * d;
        h *= del;
        if (del - 1.0).norm() < 1e-16 {
            break;
        }
    }
    // E₁(jx) = h·e^{−jx}
    let e1 = h * C64::new(x.cos(), -x.sin());
    (FRAC_PI_2 + e1.im, -e1.re)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn methods_agree_at_switch_point() {
        let x = SERIES_LIMIT;
        let (s1, c1) = series(x);
        let (s2, ci2) = continued_fraction(x);
        let c2 = EULER_GAMMA + x.ln() - ci2;
        assert!((s1 - s2).abs() < 1e-15, "{s1} {s2}");
        assert!((c1 - c2).abs() < 1e-15, "{c1} {c2}");
    }

    #[test]
    fn symmetry() {
        for &x in &[0.3, 1.7, 5.0, 40.0] {
            assert_eq!(si(-x), -si(x));
            assert_eq!(cin(-x), cin(x));
            assert!(ci(-x).is_nan());
        }
        assert_eq!(si(0.0), 0.0);
        assert_eq!(cin(0.0), 0.0);
        assert_eq!(ci(0.0), f64::NEG_INFINITY);
    }
}
