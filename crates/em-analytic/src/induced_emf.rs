//! Self and mutual impedance of sinusoidal dipoles by the induced EMF method.
//!
//! # Method
//!
//! A filament of half-length h along û with sinusoidal current I_m sin k(h − |s|) produces,
//! at a point with cylindrical coordinates (ρ, z) in its own frame, the **exact** field
//! (Balanis §8.4; Elliott, *Antenna Theory and Design*, §7.4)
//!
//! E_z = −j (η₀ I_m / 4π) [e^{−jkR₁}/R₁ + e^{−jkR₂}/R₂ − 2 cos kh · e^{−jkr₀}/r₀]
//!
//! E_ρ =  j (η₀ I_m / 4πρ) [(z−h) e^{−jkR₁}/R₁ + (z+h) e^{−jkR₂}/R₂ − 2z cos kh · e^{−jkr₀}/r₀]
//!
//! with R₁,₂ = √(ρ² + (z ∓ h)²) and r₀ = √(ρ² + z²).
//!
//! The mutual impedance referred to the loop currents is
//!
//! Z₂₁ = −(1/(I_m1 I_m2)) ∫ **E**₁ · û₂ I₂(s) ds,
//!
//! integrated numerically (adaptive Gauss-Kronrod split at the points where the integrand
//! peaks), so it works for any relative position and orientation of two non-touching
//! dipoles. The self impedance is the mutual impedance between the filament and a parallel
//! line at a distance equal to the wire radius a (thin-wire approximation).
//!
//! Impedances referred to the input (feed) currents follow from
//! Z_in = Z_m / (sin kh₁ sin kh₂), see [`loop_to_input`].

use std::f64::consts::PI;

use em_core::complex::J;
use em_core::constants::ETA0;
use em_core::quadrature::integrate_adaptive;
use em_core::special::{ci, si};
use em_core::{C64, CVec3, Vec3};

/// A straight current filament: centre, unit axis and half-length (m).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Filament {
    pub center: Vec3,
    pub axis: Vec3,
    pub half_length: f64,
}

impl Filament {
    /// Point at position `s` along the filament.
    pub fn point(&self, s: f64) -> Vec3 {
        self.center + self.axis * s
    }
}

#[inline]
fn green(k: f64, r: f64) -> C64 {
    C64::from_polar(1.0 / r, -k * r)
}

/// Exact field (V/m) at `p` of a sinusoidal filament with loop current I_m = 1 A.
pub fn sinusoidal_filament_field(k: f64, f: &Filament, p: Vec3) -> CVec3 {
    let h = f.half_length;
    let d = p - f.center;
    let z = d.dot(f.axis);
    let rho_v = d - f.axis * z;
    let rho = rho_v.norm();
    let r1 = rho.hypot(z - h);
    let r2 = rho.hypot(z + h);
    let r0 = rho.hypot(z);
    let (g1, g2, g0) = (green(k, r1), green(k, r2), green(k, r0));
    let ckh = (k * h).cos();
    let pre = ETA0 / (4.0 * PI);

    let ez = -J * pre * (g1 + g2 - 2.0 * ckh * g0);
    let mut e = CVec3::from_real(f.axis, ez);
    // On the axis the field is purely axial (the bracket of E_ρ vanishes as ρ²).
    if rho > 1e-12 * (h + z.abs()) {
        let erho = J * (pre / rho) * ((z - h) * g1 + (z + h) * g2 - 2.0 * z * ckh * g0);
        e += CVec3::from_real(rho_v * (1.0 / rho), erho);
    }
    e
}

/// Mutual impedance between two sinusoidal filaments, referred to their loop currents, Ω:
/// the voltage induced in `test` by the current of `source`. Reciprocal (Z₁₂ = Z₂₁).
pub fn mutual_impedance(k: f64, source: &Filament, test: &Filament) -> C64 {
    let h = test.half_length;
    let integrand = |s: f64| {
        let e = sinusoidal_filament_field(k, source, test.point(s));
        -e.dot_real(test.axis) * (k * (h - s.abs())).sin()
    };

    // Split at the ends and centre of the test filament and at the projections of the
    // source's ends and centre, where the integrand has its sharpest peaks.
    let mut breaks = vec![-h, 0.0, h];
    for q in [
        source.point(-source.half_length),
        source.center,
        source.point(source.half_length),
    ] {
        let s = (q - test.center).dot(test.axis);
        if s > -h && s < h {
            breaks.push(s);
        }
    }
    breaks.sort_by(f64::total_cmp);
    breaks.dedup_by(|a, b| (*a - *b).abs() <= 1e-14 * h);

    let mut z = C64::ZERO;
    for w in breaks.windows(2) {
        let r = integrate_adaptive(w[0], w[1], 1e-11, 1e-12, 20_000, integrand);
        z += r.value;
    }
    z
}

/// Self impedance of a sinusoidal dipole of wire radius `radius`, referred to its loop
/// current, Ω.
pub fn self_impedance(k: f64, f: &Filament, radius: f64) -> C64 {
    let helper = if f.axis.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let n = f.axis.cross(helper).normalized();
    let surface = Filament {
        center: f.center + n * radius,
        ..*f
    };
    mutual_impedance(k, f, &surface)
}

/// Impedance matrix (loop-referred) of a set of dipoles of equal wire radius, Ω.
pub fn impedance_matrix(k: f64, filaments: &[Filament], radius: f64) -> Vec<Vec<C64>> {
    let n = filaments.len();
    let mut z = vec![vec![C64::ZERO; n]; n];
    for i in 0..n {
        z[i][i] = self_impedance(k, &filaments[i], radius);
        for j in i + 1..n {
            let m = mutual_impedance(k, &filaments[i], &filaments[j]);
            z[i][j] = m;
            z[j][i] = m;
        }
    }
    z
}

/// Converts an impedance referred to loop currents into one referred to the feed currents,
/// Z_in = Z_m / (sin kh₁ sin kh₂). `None` if a feed current vanishes (L = nλ).
pub fn loop_to_input(z_loop: C64, kh1: f64, kh2: f64) -> Option<C64> {
    let s = kh1.sin() * kh2.sin();
    if s.abs() < 1e-12 {
        None
    } else {
        Some(z_loop / s)
    }
}

/// Classic closed-form results, used as independent references.
pub mod closed_form {
    use super::*;

    /// Self impedance of a sinusoidal dipole of length l and radius a, referred to the loop
    /// current (Balanis, eq. 8-60a and 8-60b), Ω.
    pub fn self_impedance(k: f64, length: f64, radius: f64) -> C64 {
        let kl = k * length;
        let (s, c) = kl.sin_cos();
        let r = crate::dipole::sinusoidal_radiation_resistance(kl);
        let x = ETA0 / (4.0 * PI)
            * (2.0 * si(kl) + c * (2.0 * si(kl) - si(2.0 * kl))
                - s * (2.0 * ci(kl) - ci(2.0 * kl) - ci(2.0 * k * radius * radius / length)));
        C64::new(r, x)
    }

    /// Mutual impedance of two parallel side-by-side half-wave dipoles at distance d
    /// (Balanis, eq. 8-71a and 8-71b), Ω.
    pub fn mutual_half_wave_side_by_side(k: f64, d: f64) -> C64 {
        let l = PI / k;
        let u0 = k * d;
        let root = d.hypot(l);
        let u1 = k * (root + l);
        let u2 = k * (root - l);
        let pre = ETA0 / (4.0 * PI);
        C64::new(
            pre * (2.0 * ci(u0) - ci(u1) - ci(u2)),
            -pre * (2.0 * si(u0) - si(u1) - si(u2)),
        )
    }
}
