//! Dipole models against 30-digit mpmath references
//! (`validation/reference/gen_analytic_dipoles.py`).

use em_analytic::induced_emf::{self, Filament};
use em_analytic::{CurrentDistribution, LinearDipole};
use em_core::Vec3;
use em_core::constants::C0;
use em_post::{Cut, analyze_cut, directivity_report};

const DATA: &str = include_str!("../../../validation/reference/analytic_dipoles.csv");
const F: f64 = C0; // λ = 1 m
const K: f64 = std::f64::consts::TAU;

fn rows(kind: &str) -> Vec<Vec<String>> {
    DATA.lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split(',').map(str::to_owned).collect::<Vec<_>>())
        .filter(|c| c[0] == kind)
        .collect()
}

fn num(s: &str) -> f64 {
    s.parse().unwrap_or_else(|_| panic!("invalid number {s}"))
}

#[test]
fn sinusoidal_dipoles_directivity_resistance_beamwidth() {
    println!(
        "{:>6} {:>12} {:>9} {:>12} {:>9} {:>10} {:>9}",
        "L/λ", "D", "err", "R_rad (Ω)", "err", "HPBW (°)", "err"
    );
    for r in rows("dipole") {
        let length = num(&r[1]);
        let (d_ref, r_ref, hpbw_ref) = (num(&r[2]), num(&r[3]), num(&r[4]));
        let dip = LinearDipole::sinusoidal(F, length);
        let rep = directivity_report(&dip);
        let r_int = 2.0 * rep.radiated_power; // I_m = 1 A
        let r_closed = dip.radiation_resistance();
        let hpbw = analyze_cut(&dip, Cut::Elevation { phi: 0.3 })
            .hpbw
            .unwrap()
            .to_degrees();
        let e_d = (rep.directivity - d_ref).abs() / d_ref;
        let e_r = (r_int - r_ref).abs() / r_ref;
        let e_h = (hpbw - hpbw_ref).abs();
        println!(
            "{length:>6} {:>12.9} {e_d:>9.1e} {r_int:>12.6} {e_r:>9.1e} {hpbw:>10.5} {e_h:>9.1e}",
            rep.directivity
        );
        assert!(e_d < 1e-10, "L={length}: D {} vs {d_ref}", rep.directivity);
        assert!(e_r < 1e-11, "L={length}: R {r_int} vs {r_ref}");
        // Balanis' closed form cancels catastrophically for short dipoles (terms of order 1
        // add up to (kl)²): allow an absolute round-off floor.
        assert!(
            (r_closed - r_ref).abs() < 1e-10 * r_ref + 1e-12,
            "L={length}: closed-form R {r_closed} vs {r_ref}"
        );
        assert!(e_h < 1e-7, "L={length}: HPBW {hpbw} vs {hpbw_ref}");
    }
}

#[test]
fn mutual_impedance_of_half_wave_dipoles() {
    let h = 0.25;
    for r in rows("mutual") {
        let d = num(&r[2]);
        let z_ref = em_core::C64::new(num(&r[3]), num(&r[4]));
        let a = Filament {
            center: Vec3::ZERO,
            axis: Vec3::Z,
            half_length: h,
        };
        let b = match r[1].as_str() {
            "side" => Filament {
                center: Vec3::new(d, 0.0, 0.0),
                ..a
            },
            "collinear" => Filament {
                center: Vec3::new(0.0, 0.0, d),
                ..a
            },
            other => panic!("unknown configuration {other}"),
        };
        let z = induced_emf::mutual_impedance(K, &a, &b);
        println!("{:>9} d={d:<5} Z21 = {z:.9} Ω  (ref {z_ref:.9})", r[1]);
        assert!((z - z_ref).norm() < 1e-8, "{} d={d}: {z} vs {z_ref}", r[1]);

        if r[1] == "side" {
            // Balanis closed form (8-71), an independent derivation.
            let zc = induced_emf::closed_form::mutual_half_wave_side_by_side(K, d);
            assert!(
                (zc - z_ref).norm() < 1e-9,
                "closed form d={d}: {zc} vs {z_ref}"
            );
        }
    }
}

#[test]
fn self_impedance_matches_balanis_closed_form() {
    // The induced EMF integral at ρ = a against Balanis (8-60). The closed form neglects
    // terms of order ka (the difference is linear in the radius and vanishes as a → 0), so
    // the tolerance is proportional to ka.
    for &length in &[0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 1.25, 1.5] {
        for &radius in &[1e-5, 1e-4, 1e-3] {
            let dip = LinearDipole::sinusoidal(F, length);
            let z = induced_emf::self_impedance(K, &dip.filament(), radius);
            let zc = induced_emf::closed_form::self_impedance(K, length, radius);
            let tol = 3.0 * K * radius * zc.norm();
            assert!(
                (z - zc).norm() < tol,
                "L={length} a={radius}: {z} vs closed form {zc}"
            );
        }
    }
}

#[test]
fn hertzian_and_short_dipoles() {
    for &length in &[1e-4, 1e-3, 0.01, 0.05] {
        for (dist, factor) in [
            (CurrentDistribution::Uniform, 1.0),
            (CurrentDistribution::Triangular, 0.25),
        ] {
            let dip = LinearDipole::new(F, length, dist);
            let rep = directivity_report(&dip);
            // 80π²(l/λ)² (uniform) and 20π²(l/λ)² (triangular) with the exact η₀ instead of
            // 120π. Exact for the ideal dipole; the triangular value is the limit L → 0 and
            // deviates by about (kL)²/120.
            let kl = K * length;
            let r_formula =
                factor * em_core::constants::ETA0 * kl * kl / (6.0 * std::f64::consts::PI);
            let tol = if factor == 1.0 {
                1e-12
            } else {
                kl * kl / 100.0
            };
            let r_int = 2.0 * rep.radiated_power;
            assert!(
                (r_int - r_formula).abs() < tol * r_formula,
                "{dist:?} L={length}: {r_int} vs {r_formula}"
            );
            assert!((dip.radiation_resistance() - r_formula).abs() < 1e-14 * r_formula);
            if dist == CurrentDistribution::Uniform {
                assert!((rep.directivity - 1.5).abs() < 1e-12);
            } else {
                // The triangular current has a small array-like phase effect: D → 1.5 as L → 0.
                assert!((rep.directivity - 1.5).abs() < 0.5 * (K * length).powi(2));
            }
        }
    }
}

#[test]
fn near_field_tends_to_far_field() {
    // r·E(r) e^{jkr} → F(r̂) for r → ∞, for an oblique dipole off the origin.
    let dip = LinearDipole::sinusoidal(F, 0.7)
        .with_axis(Vec3::new(0.3, -0.5, 0.8))
        .with_center(Vec3::new(0.1, 0.2, -0.1));
    let fil = dip.filament();
    let r_hat = Vec3::new(0.4, 0.7, -0.2).normalized();
    let ff = em_post::Radiator::far_field(&dip, r_hat);
    let r = 1e6;
    let e = induced_emf::sinusoidal_filament_field(K, &fil, r_hat * r);
    let scale = em_core::C64::from_polar(r, K * r);
    let diff = e * scale - ff;
    assert!(
        diff.norm() < 2e-5 * ff.norm(),
        "near {:?} far {:?}",
        e * scale,
        ff
    );
}

#[test]
fn mutual_impedance_is_reciprocal_for_skewed_dipoles() {
    // Non-parallel, non-coplanar dipoles of different lengths: Z12 = Z21 exercises both
    // E_z and E_ρ.
    let a = LinearDipole::sinusoidal(F, 0.5).filament();
    let b = LinearDipole::sinusoidal(F, 0.8)
        .with_axis(Vec3::new(1.0, 0.4, 0.6))
        .with_center(Vec3::new(0.35, -0.2, 0.3))
        .filament();
    let z12 = induced_emf::mutual_impedance(K, &a, &b);
    let z21 = induced_emf::mutual_impedance(K, &b, &a);
    println!("Z12 = {z12}, Z21 = {z21}");
    assert!((z12 - z21).norm() < 1e-8 * z12.norm(), "{z12} vs {z21}");
}
