//! Contraste de las funciones especiales con valores de referencia de 50 dígitos
//! (mpmath), generados por `validation/reference/gen_special_functions.py`.
//!
//! Criterio de error mixto: |f − ref| / max(|ref|, envolvente), donde la envolvente es el
//! tamaño típico de la función en ese punto. Así no se exige precisión relativa en los
//! ceros, donde el error relativo no tiene sentido, pero sí en todo lo demás.

use em_core::C64;
use em_core::special::{bessel_i0e, bessel_i1e, bessel_jy01, sici};

const DATA: &str = include_str!("../../../validation/reference/special_functions.csv");

struct Row {
    func: String,
    z: C64,
    reference: C64,
}

fn rows() -> Vec<Row> {
    DATA.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("func"))
        .map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            let p = |s: &str| {
                s.parse::<f64>()
                    .unwrap_or_else(|_| panic!("número inválido: {s}"))
            };
            Row {
                func: c[0].to_owned(),
                z: C64::new(p(c[1]), p(c[2])),
                reference: C64::new(p(c[3]), p(c[4])),
            }
        })
        .collect()
}

fn check(func: &str, tol: f64, eval: impl Fn(C64) -> C64, envelope: impl Fn(C64) -> f64) {
    let mut n = 0;
    let mut worst = (0.0_f64, C64::ZERO);
    for r in rows().into_iter().filter(|r| r.func == func) {
        let v = eval(r.z);
        let err = (v - r.reference).norm() / r.reference.norm().max(envelope(r.z));
        assert!(
            err <= tol,
            "{func}({}) = {v}, referencia {}, error {err:.3e} > {tol:.0e}",
            r.z,
            r.reference
        );
        if err > worst.0 {
            worst = (err, r.z);
        }
        n += 1;
    }
    assert!(n > 0, "no hay datos para {func}");
    println!(
        "{func:>4}: {n:4} puntos, error máximo {:.2e} en z = {}",
        worst.0, worst.1
    );
}

fn bessel_env(z: C64) -> f64 {
    z.im.abs().exp() / z.norm().max(1.0).sqrt()
}

#[test]
fn bessel_j_y_against_mpmath() {
    let tol = 1e-13;
    check("j0", tol, |z| bessel_jy01(z).j0, bessel_env);
    check("j1", tol, |z| bessel_jy01(z).j1, bessel_env);
    check("y0", tol, |z| bessel_jy01(z).y0, bessel_env);
    check("y1", tol, |z| bessel_jy01(z).y1, bessel_env);
}

#[test]
fn bessel_i_scaled_against_mpmath() {
    let env = |z: C64| 1.0 / z.norm().max(1.0).sqrt();
    check("i0e", 1e-13, bessel_i0e, env);
    check("i1e", 1e-13, bessel_i1e, env);
}

#[test]
fn sine_cosine_integrals_against_mpmath() {
    let env = |z: C64| 1.0 / z.re.max(1.0);
    check("si", 1e-15, |z| C64::from(sici(z.re).si), env);
    check("ci", 5e-15, |z| C64::from(sici(z.re).ci), env);
    check("cin", 1e-15, |z| C64::from(sici(z.re).cin), |_| 0.0);
}
