//! Phase 1 acceptance: the analytical cases of `PLAN.md` §9.1.
//!
//! Each reference value is the one written in the plan (textbook values, rounded), so the
//! tolerance is half a unit of its last digit unless stated otherwise. The tighter checks
//! against 30-digit references live in `reference_dipoles.rs`.
//!
//! Print the table with:
//! `cargo test -p em-analytic --test acceptance_9_1 -- --nocapture`

use std::f64::consts::PI;

use em_analytic::induced_emf;
use em_analytic::{CircularLoop, LinearDipole, Monopole};
use em_core::Vec3;
use em_core::constants::C0;
use em_post::{Cut, analyze_cut, directivity_report};

const F: f64 = C0; // λ = 1 m
const K: f64 = std::f64::consts::TAU;
/// "Very thin wire" for the impedance cases.
const THIN: f64 = 1e-6;

/// Formats with `digits` significant digits, switching to exponent form for small values.
fn sig(x: f64, digits: usize) -> String {
    if x != 0.0 && x.abs() < 1e-2 {
        format!("{:.*e}", digits - 1, x)
    } else {
        let int_digits = (x.abs().log10().floor() as i64 + 1).max(1) as usize;
        format!("{:.*}", digits.saturating_sub(int_digits), x)
    }
}

struct Table {
    rows: Vec<(String, String, f64, f64, f64)>,
}

impl Table {
    fn check(&mut self, case: &str, quantity: &str, value: f64, reference: f64, tol: f64) {
        self.rows
            .push((case.into(), quantity.into(), value, reference, tol));
    }

    fn finish(self) {
        println!(
            "\n{:<26} {:<16} {:>14} {:>12} {:>10}  ok",
            "case", "quantity", "computed", "PLAN §9.1", "tolerance"
        );
        let mut failed = Vec::new();
        for (case, q, v, r, tol) in &self.rows {
            let ok = (v - r).abs() <= *tol;
            println!(
                "{case:<26} {q:<16} {:>14} {:>12} {tol:>10.1e}  {}",
                sig(*v, 8),
                sig(*r, 4),
                if ok { "✔" } else { "✘" }
            );
            if !ok {
                failed.push(format!("{case} / {q}: {v} vs {r} (tol {tol})"));
            }
        }
        assert!(failed.is_empty(), "failed checks:\n{}", failed.join("\n"));
    }
}

#[test]
fn plan_section_9_1() {
    let mut t = Table { rows: Vec::new() };

    // Hertzian dipole: D = 1.5 (1.76 dBi); R_r = 80π²(l/λ)². The plan's formula uses
    // η ≈ 120π; with the exact η₀ the value is 0.069 % lower, hence the 0.1 % tolerance.
    let l = 0.01;
    let hz = LinearDipole::hertzian(F, l);
    let rep = directivity_report(&hz);
    t.check("Hertzian dipole", "D", rep.directivity, 1.5, 5e-13);
    t.check(
        "Hertzian dipole",
        "D (dBi)",
        rep.directivity_dbi(),
        1.76,
        0.005,
    );
    let rr_plan = 80.0 * PI * PI * l * l;
    t.check(
        "Hertzian dipole l=0.01λ",
        "R_r (Ω)",
        2.0 * rep.radiated_power,
        rr_plan,
        1e-3 * rr_plan,
    );

    // λ/2 dipole. The plan (after Balanis) quotes D ≈ 1.643; the exact value for the
    // sinusoidal current is 4/Cin(2π) = 1.6409, and 1.643 comes from rounding Cin(2π) to
    // 2.435. Both round to 2.15 dBi. HPBW ≈ 78°, Z ≈ 73.1 + j42.5 Ω (very thin wire).
    let hw = LinearDipole::sinusoidal(F, 0.5);
    let rep = directivity_report(&hw);
    t.check("λ/2 dipole", "D", rep.directivity, 1.643, 2.5e-3);
    t.check("λ/2 dipole", "D (dBi)", rep.directivity_dbi(), 2.15, 0.005);
    let e_plane = analyze_cut(&hw, Cut::Elevation { phi: 0.0 });
    t.check(
        "λ/2 dipole",
        "HPBW E (°)",
        e_plane.hpbw.unwrap().to_degrees(),
        78.0,
        0.5,
    );
    let z = induced_emf::self_impedance(K, &hw.filament(), THIN);
    t.check("λ/2 dipole a=1e-6λ", "R (Ω)", z.re, 73.1, 0.05);
    t.check("λ/2 dipole a=1e-6λ", "X (Ω)", z.im, 42.5, 0.05);

    // λ dipole: D ≈ 2.41 (3.82 dBi), HPBW ≈ 47.8°.
    let fw = LinearDipole::sinusoidal(F, 1.0);
    let rep = directivity_report(&fw);
    t.check("λ dipole", "D", rep.directivity, 2.41, 0.005);
    t.check("λ dipole", "D (dBi)", rep.directivity_dbi(), 3.82, 0.005);
    let hpbw = analyze_cut(&fw, Cut::Elevation { phi: 0.0 })
        .hpbw
        .unwrap()
        .to_degrees();
    t.check("λ dipole", "HPBW E (°)", hpbw, 47.8, 0.05);

    // λ/4 monopole over infinite PEC: Z ≈ 36.5 + j21.3 Ω, D ≈ 5.16 dBi.
    let mono = Monopole::new(F, 0.25);
    let rep = directivity_report(&mono);
    t.check(
        "λ/4 monopole, PEC",
        "D (dBi)",
        rep.directivity_dbi(),
        5.16,
        0.005,
    );
    let z = mono.input_impedance(THIN).unwrap();
    t.check("λ/4 monopole a=1e-6λ", "R (Ω)", z.re, 36.5, 0.05);
    t.check("λ/4 monopole a=1e-6λ", "X (Ω)", z.im, 21.3, 0.05);
    // Image theory: exactly twice the dipole's directivity and half its impedance.
    t.check(
        "λ/4 monopole, PEC",
        "D / D(λ/2 dip.)",
        rep.directivity / directivity_report(&hw).directivity,
        2.0,
        1e-12,
    );

    // Small loop: R_r = 20π²(C/λ)⁴ (η ≈ 120π), D = 1.5. The uniform-current loop tends to
    // these values as C → 0; at C = 0.01λ the deviation is O((ka)²) ≈ 1e-4.
    let c = 0.01;
    let lp = CircularLoop::new(F, c / (2.0 * PI));
    let rep = directivity_report(&lp);
    t.check("small loop C=0.01λ", "D", rep.directivity, 1.5, 1e-4);
    let rr_plan = 20.0 * PI.powi(2) * c.powi(4);
    t.check(
        "small loop C=0.01λ",
        "R_r (Ω)",
        2.0 * rep.radiated_power,
        rr_plan,
        1e-3 * rr_plan,
    );

    // Two parallel λ/2 dipoles side by side at d = λ/2: Z₁₂ ≈ −12.5 − j29.9 Ω.
    let a = hw.filament();
    let b = hw.clone().with_center(Vec3::new(0.5, 0.0, 0.0)).filament();
    let z12 = induced_emf::mutual_impedance(K, &a, &b);
    t.check("2 × λ/2 dipoles, d=λ/2", "R12 (Ω)", z12.re, -12.5, 0.05);
    t.check("2 × λ/2 dipoles, d=λ/2", "X12 (Ω)", z12.im, -29.9, 0.05);

    t.finish();
}
