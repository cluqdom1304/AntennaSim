//! Sphere integration and cut analysis on synthetic patterns with closed-form answers.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use em_core::constants::{C0, ETA0};
use em_core::{C64, CVec3, Vec3};
use em_post::{
    Cut, Domain, Radiator, SphereQuadrature, analyze_cut, directivity_report, radiation_intensity,
};

/// U = cosⁿθ in the upper hemisphere (a classic model of a directive antenna).
/// D = 2(n+1); HPBW = 2·acos(2^{−1/n}).
struct CosinePower {
    n: i32,
}

impl Radiator for CosinePower {
    fn frequency(&self) -> f64 {
        C0 // λ = 1 m, k = 2π
    }
    fn far_field(&self, r: Vec3) -> CVec3 {
        let d = em_post::Direction::from_vector(r);
        let amp = (2.0 * ETA0 * r.z.max(0.0).powi(self.n)).sqrt();
        CVec3::from_real(Vec3::theta_hat(d.theta, d.phi), C64::new(amp, 0.0))
    }
    fn extent(&self) -> f64 {
        self.n as f64 / (2.0 * TAU)
    }
    fn domain(&self) -> Domain {
        Domain::UpperHemisphere
    }
}

#[test]
fn quadrature_integrates_polynomials_exactly() {
    let q = SphereQuadrature::new(6, 12, Domain::FullSphere);
    let area = q.integrate(|_| 1.0);
    assert!((area - 4.0 * PI).abs() < 1e-13);
    // ∮ x² dΩ = 4π/3, ∮ x²y²z² dΩ = 4π/105.
    let x2 = q.integrate(|r| r.x * r.x);
    assert!((x2 - 4.0 * PI / 3.0).abs() < 1e-13);
    let xyz = q.integrate(|r| (r.x * r.y * r.z).powi(2));
    assert!((xyz - 4.0 * PI / 105.0).abs() < 1e-14);
    let h = SphereQuadrature::new(6, 12, Domain::UpperHemisphere);
    assert!((h.integrate(|r| r.z) - PI).abs() < 1e-13);
}

#[test]
fn cosine_power_directivity_and_beamwidth() {
    for n in [1, 2, 4, 10, 40] {
        let src = CosinePower { n };
        let rep = directivity_report(&src);
        let d_exact = 2.0 * (n as f64 + 1.0);
        assert!(
            (rep.directivity - d_exact).abs() < 1e-11 * d_exact,
            "n={n}: D={} vs {d_exact}",
            rep.directivity
        );
        assert!(rep.maximum.direction.theta < 1e-6);

        let hpbw_exact = 2.0 * 2f64.powf(-1.0 / n as f64).acos();
        for cut in [Cut::Elevation { phi: 0.0 }, Cut::Elevation { phi: 1.0 }] {
            let a = analyze_cut(&src, cut);
            let hpbw = a.hpbw.expect("directive pattern");
            assert!(
                (hpbw - hpbw_exact).abs() < 1e-9,
                "n={n}: {hpbw} vs {hpbw_exact}"
            );
            assert!(a.peak.angle.abs() < 1e-6);
            // Null at the horizon on both sides; the field vanishes below.
            let fnbw = a.fnbw.unwrap();
            // cos^40 underflows to zero slightly before the horizon.
            assert!((fnbw - PI).abs() < 1e-6, "fnbw {fnbw}");
            assert!(a.side_lobes.is_empty());
        }
    }
}

#[test]
fn flat_cut_has_no_beamwidth() {
    let src = CosinePower { n: 2 };
    let a = analyze_cut(&src, Cut::Azimuth { theta: 0.7 });
    assert!(a.flat && a.hpbw.is_none() && a.fnbw.is_none() && a.side_lobes.is_empty());
    let u = radiation_intensity(&src, Vec3::r_hat(0.7, 0.0));
    assert!((a.peak.intensity - u).abs() < 1e-15 * u);
}

#[test]
fn elevation_cut_parametrization() {
    let c = Cut::Elevation { phi: 0.25 };
    let d = c.direction(-FRAC_PI_2);
    assert!((d.theta - FRAC_PI_2).abs() < 1e-15);
    assert!((d.phi - (0.25 + PI)).abs() < 1e-14);
    assert!((c.wrap(3.0 * PI) - -PI).abs() < 1e-15);
    assert_eq!(Cut::Azimuth { theta: FRAC_PI_2 }.label(), "azimuth θ=90°");
}
