//! Arrays: directivity against closed forms, beam parameters against brute force, pattern
//! multiplication, and power conservation against induced-EMF impedances.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use em_analytic::{Isotropic, LinearDipole, induced_emf};
use em_arrays::{ArrayFactor, PhasedArray, excitation, isotropic_directivity, layout};
use em_core::constants::C0;
use em_core::{C64, CVec3, Vec3};
use em_post::{Cut, Radiator, analyze_cut, directivity_report, radiated_power};

const F: f64 = C0; // λ = 1 m
const K: f64 = TAU;

fn isotropic_array(af: ArrayFactor) -> PhasedArray<Isotropic> {
    PhasedArray::new(Isotropic::new(F), af)
}

#[test]
fn linear_isotropic_arrays_match_closed_form() {
    // (N, d/λ, β in units of kd): broadside, endfire, steered, grating lobes.
    let cases = [
        (2, 0.5, 0.0),
        (5, 0.5, 0.0),
        (10, 0.5, 0.0),
        (10, 0.25, -1.0),
        (8, 0.3, -0.5),
        (6, 1.3, 0.0),
        (16, 0.7, 0.4),
    ];
    for (n, d, beta) in cases {
        let pos = layout::linear(n, d, Vec3::X);
        let w = excitation::progressive(n, 1, beta * K * d, 0.0);
        let arr = isotropic_array(ArrayFactor::new(F, pos, w));
        let rep = directivity_report(&arr);
        let d_ref = isotropic_directivity(&arr.factor, rep.maximum.direction.r_hat());
        assert!(
            (rep.directivity - d_ref).abs() < 1e-10 * d_ref,
            "N={n} d={d} β={beta}: {} vs {d_ref}",
            rep.directivity
        );
        if beta == 0.0 && d == 0.5 {
            // Uniform broadside array with λ/2 spacing: D = N exactly.
            assert!((rep.directivity - n as f64).abs() < 1e-10 * n as f64);
        }
    }
}

#[test]
fn planar_isotropic_arrays_match_closed_form() {
    let k = K;
    for (nx, ny, dx, dy, steer) in [
        (4, 4, 0.5, 0.5, Vec3::Z),
        (6, 3, 0.6, 0.45, Vec3::r_hat(0.5, 0.8)),
        (8, 8, 0.5, 0.5, Vec3::r_hat(0.3, 2.0)),
    ] {
        let pos = layout::rectangular(nx, ny, dx, dy, Vec3::X, Vec3::Y);
        let w = excitation::steering(k, &pos, steer);
        let arr = isotropic_array(ArrayFactor::new(F, pos, w));
        let rep = directivity_report(&arr);
        let d_ref = isotropic_directivity(&arr.factor, steer);
        assert!(
            (rep.directivity - d_ref).abs() < 1e-10 * d_ref,
            "{nx}×{ny}: {} vs {d_ref}",
            rep.directivity
        );
        // The beam points where it was steered (or at its mirror image through the
        // array plane, which is equivalent for a planar array of isotropic sources).
        let r = rep.maximum.direction.r_hat();
        let mirror = Vec3::new(steer.x, steer.y, -steer.z);
        let err = (r - steer).norm().min((r - mirror).norm());
        assert!(err < 1e-6, "{nx}×{ny}: beam at {r:?}, steered to {steer:?}");
    }
}

/// |AF|² of a uniform broadside linear array along z, as a function of θ.
fn uniform_af2(n: usize, d: f64, theta: f64) -> f64 {
    let psi = K * d * theta.cos();
    let (num, den) = ((n as f64 * psi / 2.0).sin(), (psi / 2.0).sin());
    if den.abs() < 1e-12 {
        1.0
    } else {
        (num / (n as f64 * den)).powi(2)
    }
}

#[test]
fn uniform_array_beamwidth_and_side_lobes_by_brute_force() {
    for (n, d) in [(10, 0.5), (20, 0.5), (7, 0.8)] {
        let arr = isotropic_array(ArrayFactor::uniform(F, layout::linear(n, d, Vec3::Z)));
        let a = analyze_cut(&arr, Cut::Elevation { phi: 0.0 });

        // Brute force on |AF|²(θ): the main beam is at θ = 90°.
        let half = |t: f64| uniform_af2(n, d, t) - 0.5;
        let (mut lo, mut hi) = (FRAC_PI_2, PI);
        for _ in 0..200 {
            let m = 0.5 * (lo + hi);
            if half(m) > 0.0 { lo = m } else { hi = m }
        }
        let hpbw_ref = 2.0 * (0.5 * (lo + hi) - FRAC_PI_2);
        let m = 2_000_000;
        let mut sll = 0.0_f64;
        let mut past_null = false;
        let mut prev = 1.0;
        for i in 0..=m {
            let t = FRAC_PI_2 + FRAC_PI_2 * i as f64 / m as f64;
            let v = uniform_af2(n, d, t);
            if v > prev {
                past_null = true;
            }
            if past_null {
                sll = sll.max(v);
            }
            prev = v;
        }
        let sll_ref = 10.0 * sll.log10();

        let hpbw = a.hpbw.unwrap();
        let sll_db = a.side_lobe_level_db().unwrap();
        println!(
            "N={n} d={d}: HPBW {:.6}° (ref {:.6}°), SLL {sll_db:.6} dB (ref {sll_ref:.6} dB)",
            hpbw.to_degrees(),
            hpbw_ref.to_degrees()
        );
        assert!((hpbw - hpbw_ref).abs() < 1e-9);
        assert!((sll_db - sll_ref).abs() < 1e-6);
        // First nulls of a broadside array: θ = 90° ± asin(λ/(Nd)).
        let fnbw_ref = 2.0 * (1.0 / (n as f64 * d)).asin();
        assert!((a.fnbw.unwrap() - fnbw_ref).abs() < 1e-8);
        // Two symmetric main lobes in a full elevation cut (θ = 90° at φ and φ + 180°).
        assert_eq!(a.main_lobes.len(), 2);
    }

    // Large uniform array: the first side lobe tends to −13.26 dB.
    let arr = isotropic_array(ArrayFactor::uniform(F, layout::linear(100, 0.5, Vec3::Z)));
    let sll = analyze_cut(&arr, Cut::Elevation { phi: 0.0 })
        .side_lobe_level_db()
        .unwrap();
    assert!((sll - -13.26).abs() < 0.01, "SLL {sll}");
}

#[test]
fn pattern_multiplication_equals_sum_of_displaced_elements() {
    let element = LinearDipole::sinusoidal(F, 0.5).with_axis(Vec3::new(0.0, 0.3, 1.0));
    let pos = layout::rectangular(3, 2, 0.6, 0.4, Vec3::X, Vec3::Y);
    let w: Vec<C64> = (0..6)
        .map(|i| C64::from_polar(1.0 + 0.1 * i as f64, 0.7 * i as f64))
        .collect();
    let arr = PhasedArray::new(element.clone(), ArrayFactor::new(F, pos.clone(), w.clone()));
    for r in [Vec3::r_hat(0.3, 0.2), Vec3::r_hat(2.0, 4.0), Vec3::X] {
        let mut sum = CVec3::ZERO;
        for (p, wi) in pos.iter().zip(&w) {
            sum += element
                .clone()
                .with_center(*p)
                .with_current(*wi)
                .far_field(r);
        }
        let diff = arr.far_field(r) - sum;
        assert!(diff.norm() < 1e-12 * sum.norm());
    }
}

/// A set of dipoles radiating together (any positions and orientations).
struct Dipoles(Vec<LinearDipole>);

impl Radiator for Dipoles {
    fn frequency(&self) -> f64 {
        F
    }
    fn far_field(&self, r: Vec3) -> CVec3 {
        let mut s = CVec3::ZERO;
        for d in &self.0 {
            s += d.far_field(r);
        }
        s
    }
    fn extent(&self) -> f64 {
        self.0.iter().map(|d| d.extent()).fold(0.0, f64::max)
    }
}

/// ½ Re(Iᴴ Z I) with loop-referred currents and impedances.
fn circuit_power(dipoles: &[LinearDipole], radius: f64) -> f64 {
    let fil: Vec<_> = dipoles.iter().map(|d| d.filament()).collect();
    let z = induced_emf::impedance_matrix(K, &fil, radius);
    let mut p = C64::ZERO;
    for (i, di) in dipoles.iter().enumerate() {
        for (j, dj) in dipoles.iter().enumerate() {
            p += di.current.conj() * z[i][j] * dj.current;
        }
    }
    0.5 * p.re
}

#[test]
fn radiated_power_equals_circuit_power() {
    // P_rad from the far field over the sphere must equal the power delivered through the
    // induced-EMF impedance matrix. This ties the near-field formulas (and the sign of
    // E_ρ for non-parallel elements) to the far-field ones. The wire radius only enters
    // through the self terms, as O((ka)²).
    let radius = 1e-6;
    let cases: Vec<Vec<LinearDipole>> = vec![
        // Two λ/2 side by side, in quadrature (classic end-fire pair).
        vec![
            LinearDipole::sinusoidal(F, 0.5),
            LinearDipole::sinusoidal(F, 0.5)
                .with_center(Vec3::new(0.25, 0.0, 0.0))
                .with_current(C64::new(0.0, -1.0)),
        ],
        // Collinear pair of different lengths.
        vec![
            LinearDipole::sinusoidal(F, 0.5),
            LinearDipole::sinusoidal(F, 0.7)
                .with_center(Vec3::new(0.0, 0.0, 0.8))
                .with_current(C64::new(0.6, 0.3)),
        ],
        // Skewed, non-parallel dipoles (V-like, turnstile-like, echelon).
        vec![
            LinearDipole::sinusoidal(F, 0.5).with_axis(Vec3::new(1.0, 0.0, 1.0)),
            LinearDipole::sinusoidal(F, 0.45)
                .with_axis(Vec3::new(-1.0, 0.2, 1.0))
                .with_center(Vec3::new(0.6, 0.1, 0.0))
                .with_current(C64::new(0.2, 0.9)),
            LinearDipole::sinusoidal(F, 1.2)
                .with_axis(Vec3::Y)
                .with_center(Vec3::new(-0.3, 0.2, 0.7))
                .with_current(C64::new(-0.5, 0.1)),
        ],
    ];
    for (i, dipoles) in cases.into_iter().enumerate() {
        let p_circuit = circuit_power(&dipoles, radius);
        let p_rad = radiated_power(&Dipoles(dipoles));
        println!("case {i}: P_rad = {p_rad:.12} W, ½Re(IᴴZI) = {p_circuit:.12} W");
        assert!(
            (p_rad - p_circuit).abs() < 1e-8 * p_rad,
            "case {i}: {p_rad} vs {p_circuit}"
        );
    }
}
