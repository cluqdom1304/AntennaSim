//! Tabulated values (Abramowitz & Stegun, *Handbook of Mathematical Functions*) and
//! analytical identities.

use std::f64::consts::PI;

use approx::assert_relative_eq;
use em_core::C64;
use em_core::special::*;

fn re(x: f64) -> C64 {
    C64::new(x, 0.0)
}

#[test]
fn bessel_table_9_1() {
    // A&S Table 9.1 (x = 1 and x = 10).
    let cases = [
        (
            1.0,
            0.765_197_686_557_966_6,
            0.440_050_585_744_933_5,
            0.088_256_964_215_676_96,
            -0.781_212_821_300_288_7,
        ),
        (
            10.0,
            -0.245_935_764_451_348_3,
            0.043_472_746_168_861_44,
            0.055_671_167_283_599_39,
            0.249_015_424_206_953_9,
        ),
    ];
    for (x, j0, j1, y0, y1) in cases {
        let v = bessel_jy01(re(x));
        assert_relative_eq!(v.j0.re, j0, max_relative = 1e-15);
        assert_relative_eq!(v.j1.re, j1, max_relative = 1e-14);
        assert_relative_eq!(v.y0.re, y0, max_relative = 1e-14);
        assert_relative_eq!(v.y1.re, y1, max_relative = 1e-15);
        for c in [v.j0, v.j1, v.y0, v.y1] {
            assert_eq!(
                c.im, 0.0,
                "non-zero imaginary part for a positive real argument"
            );
        }
    }
}

#[test]
fn bessel_i_table_9_8() {
    // A&S Table 9.8: I₀(1) = 1.266 065 877 752, I₁(1) = 0.565 159 103 992.
    assert_relative_eq!(
        bessel_i0(re(1.0)).re,
        1.266_065_877_752_008_4,
        max_relative = 1e-15
    );
    assert_relative_eq!(
        bessel_i1(re(1.0)).re,
        0.565_159_103_992_485_0,
        max_relative = 1e-15
    );
}

#[test]
fn first_zero_of_j0() {
    // A&S Table 9.5: j₀,₁ = 2.404 825 557 695 77
    let j = bessel_j0(re(2.404_825_557_695_773)).re;
    assert!(j.abs() < 1e-15, "J₀(j₀,₁) = {j}");
}

#[test]
fn wronskian_over_complex_plane() {
    // A&S 9.1.16: J₁(z)Y₀(z) − J₀(z)Y₁(z) = 2/(πz)
    for i in 0..40 {
        let r = 0.05 * 1.25_f64.powi(i); // 0.05 … ~300
        for k in 0..24 {
            let z = C64::from_polar(r, -PI + (k as f64 + 0.5) * PI / 12.0);
            if z.im.abs() > 300.0 {
                continue;
            }
            let v = bessel_jy01(z);
            let w = v.j1 * v.y0 - v.j0 * v.y1;
            let exact = 2.0 / (PI * z);
            let scale = (2.0 * z.im.abs()).exp() / z.norm();
            assert!(
                (w - exact).norm() <= 1e-13 * scale.max(exact.norm()),
                "z = {z}: {w} vs {exact}"
            );
        }
    }
}

#[test]
fn skin_effect_ratio_large_argument() {
    // Copper (σ = 5.8·10⁷ S/m), a = 1 mm, f = 10 GHz: |γa| ≈ 2·10³ with arg π/4.
    // I₀/I₁ → 1 + 1/(2z) + … ; the computation must not overflow.
    let z = C64::from_polar(2.0e3, PI / 4.0);
    let ratio = bessel_i0_over_i1(z);
    let approx = 1.0 + 1.0 / (2.0 * z) + 3.0 / (8.0 * z * z);
    assert!((ratio - approx).norm() < 1e-9, "{ratio} vs {approx}");
    // Unscaled, I₀ would overflow: Re z ≈ 1414 > 709.
    assert!(bessel_i0(z).re.is_infinite());
}

#[test]
fn sine_cosine_table_5_1() {
    // A&S Table 5.1.
    let v = sici(1.0);
    assert_relative_eq!(v.si, 0.946_083_070_367_183_0, max_relative = 1e-15);
    assert_relative_eq!(v.ci, 0.337_403_922_900_968_1, max_relative = 1e-15);
    let v = sici(10.0);
    assert_relative_eq!(v.si, 1.658_347_594_218_874, max_relative = 1e-15);
    assert_relative_eq!(v.ci, -0.045_456_433_004_455_37, max_relative = 1e-14);
    // Wilbraham-Gibbs constant: Si(π) = 1.851 937 051 982 466
    assert_relative_eq!(si(PI), 1.851_937_051_982_466, max_relative = 1e-15);
    // Limits: Si(∞) = π/2, Ci(∞) = 0
    assert!((si(1e8) - PI / 2.0).abs() < 1e-8);
    assert!(ci(1e8).abs() < 1e-8);
}

#[test]
fn half_wave_dipole_radiation_resistance() {
    // Balanis (4-93): R_r = η/(4π)·Cin(2π) ≈ 73.08 Ω for the λ/2 dipole.
    let cin_2pi = cin(2.0 * PI);
    assert_relative_eq!(cin_2pi, 2.437_653_393_057_224, max_relative = 1e-15);
    let rr = em_core::constants::ETA0 / (4.0 * PI) * cin_2pi;
    assert!((rr - 73.08).abs() < 0.01, "R_r = {rr}");
}
