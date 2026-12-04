//! Quadratures: tabulated nodes and weights (A&S Table 25.4), polynomial exactness and
//! integrals with known values.

use std::f64::consts::PI;

use approx::assert_relative_eq;
use em_core::C64;
use em_core::quadrature::{GaussLegendre, integrate_adaptive};

#[test]
fn gauss_legendre_table_25_4() {
    // (n, positive nodes, weights), A&S Table 25.4.
    let table: [(usize, &[f64], &[f64]); 4] = [
        (2, &[0.577_350_269_189_626], &[1.0]),
        (
            3,
            &[0.0, 0.774_596_669_241_483],
            &[0.888_888_888_888_889, 0.555_555_555_555_556],
        ),
        (
            4,
            &[0.339_981_043_584_856, 0.861_136_311_594_053],
            &[0.652_145_154_862_546, 0.347_854_845_137_454],
        ),
        (
            5,
            &[0.0, 0.538_469_310_105_683, 0.906_179_845_938_664],
            &[
                0.568_888_888_888_889,
                0.478_628_670_499_366,
                0.236_926_885_056_189,
            ],
        ),
    ];
    for (n, xs, ws) in table {
        let g = GaussLegendre::new(n);
        let half = n / 2;
        let pos_nodes = &g.nodes()[half..];
        let pos_weights = &g.weights()[half..];
        for ((x, w), (xt, wt)) in pos_nodes.iter().zip(pos_weights).zip(xs.iter().zip(ws)) {
            assert!((x - xt).abs() < 1e-15, "n={n}: node {x} vs {xt}");
            assert!((w - wt).abs() < 1e-15, "n={n}: weight {w} vs {wt}");
        }
    }
    // Closed forms.
    let g = GaussLegendre::new(3);
    assert_relative_eq!(g.nodes()[2], (0.6_f64).sqrt(), max_relative = 1e-16);
    assert_relative_eq!(g.weights()[1], 8.0 / 9.0, max_relative = 1e-15);
}

#[test]
fn gauss_legendre_exact_for_degree_2n_minus_1() {
    for n in [1, 2, 3, 7, 16, 33, 64] {
        let g = GaussLegendre::new(n);
        for deg in 0..2 * n {
            // ∫₋₁¹ xᵈ dx = 2/(d+1) if d is even, 0 if odd.
            let exact = if deg % 2 == 0 {
                2.0 / (deg as f64 + 1.0)
            } else {
                0.0
            };
            let v = g.integrate(-1.0, 1.0, |x| x.powi(deg as i32));
            assert!(
                (v - exact).abs() < 2e-15,
                "n={n}, degree {deg}: {v} vs {exact}"
            );
        }
    }
}

#[test]
fn gauss_legendre_high_order_is_consistent() {
    for n in [100, 257, 500, 1000] {
        let g = GaussLegendre::new(n);
        let sum: f64 = g.weights().iter().sum();
        assert!((sum - 2.0).abs() < 1e-13, "n={n}: Σw = {sum}");
        assert!(
            g.nodes().windows(2).all(|p| p[0] < p[1]),
            "n={n}: nodes not sorted"
        );
        assert!(g.weights().iter().all(|&w| w > 0.0));
        let v = g.integrate(0.0, PI, f64::sin);
        assert!((v - 2.0).abs() < 1e-13, "n={n}: ∫sin = {v}");
    }
}

#[test]
fn gauss_legendre_smooth_and_complex_integrands() {
    let g = GaussLegendre::new(20);
    // ∫₀¹ eˣ dx = e − 1
    assert_relative_eq!(
        g.integrate(0.0, 1.0, f64::exp),
        std::f64::consts::E - 1.0,
        max_relative = 1e-15
    );
    // ∫₀^{2π} e^{−jx}·e^{jx} dx = 2π ; ∫₀^{2π} e^{−j3x} dx = 0
    let v: C64 = g.integrate(0.0, 2.0 * PI, |x| C64::from_polar(1.0, -3.0 * x));
    assert!(v.norm() < 1e-13);
    // ∫₀¹ 1/(1+x²) dx = π/4
    assert_relative_eq!(
        g.integrate(0.0, 1.0, |x| 1.0 / (1.0 + x * x)),
        PI / 4.0,
        max_relative = 1e-15
    );
}

#[test]
fn adaptive_handles_endpoint_singularities() {
    // ∫₀¹ ln x dx = −1
    let r = integrate_adaptive(0.0, 1.0, 1e-14, 1e-14, 200, f64::ln);
    assert!(r.converged && (r.value + 1.0).abs() < 1e-13, "{r:?}");
    // ∫₀¹ x^{−1/2} dx = 2
    let r = integrate_adaptive(0.0, 1.0, 1e-12, 1e-12, 500, |x: f64| 1.0 / x.sqrt());
    assert!(r.converged && (r.value - 2.0).abs() < 1e-11, "{r:?}");
    // Honest error estimate: the actual error does not exceed the estimate.
    let r = integrate_adaptive(0.0, 1.0, 1e-10, 0.0, 200, |x: f64| (x * 50.0).sin().powi(2));
    let exact = 0.5 - (100.0_f64).sin() / 200.0;
    assert!(
        (r.value - exact).abs() <= r.error.max(1e-15),
        "{r:?} vs {exact}"
    );
}

#[test]
fn adaptive_complex_oscillatory() {
    // ∫₀^{10} e^{−j x²} dx — Fresnel integral; mpmath reference:
    // = √(π/2)·[C(t) − j·S(t)], t = 10·√(2/π)  (mpmath, fresnelc/fresnels)
    let r = integrate_adaptive(0.0, 10.0, 1e-13, 1e-13, 2000, |x| {
        C64::from_polar(1.0, -x * x)
    });
    let reference = C64::new(0.601_125_184_813_444_3, -0.583_670_899_929_623_3);
    assert!(r.converged, "{r:?}");
    assert!(
        (r.value - reference).norm() < 1e-12,
        "{} vs {reference}",
        r.value
    );
}

#[test]
fn adaptive_reports_non_convergence() {
    // 1/x on (0, 1] diverges: convergence must not be reported.
    let r = integrate_adaptive(0.0, 1.0, 1e-10, 1e-10, 50, |x: f64| 1.0 / x);
    assert!(!r.converged);
}
