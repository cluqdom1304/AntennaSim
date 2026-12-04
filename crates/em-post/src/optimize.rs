//! Small derivative-free optimizers used to refine pattern maxima and minima.

const INV_PHI: f64 = 0.618_033_988_749_894_8;

/// Maximizes `f` on [a, b] by golden-section search, assuming it is unimodal there.
/// Returns (x, f(x)).
pub(crate) fn golden_max(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> (f64, f64) {
    let (mut a, mut b) = (a, b);
    let mut c = b - INV_PHI * (b - a);
    let mut d = a + INV_PHI * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..200 {
        if (b - a).abs() <= tol {
            break;
        }
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - INV_PHI * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + INV_PHI * (b - a);
            fd = f(d);
        }
    }
    if fc >= fd { (c, fc) } else { (d, fd) }
}

/// Minimizes `f` on [a, b] by golden-section search. Returns (x, f(x)).
pub(crate) fn golden_min(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> (f64, f64) {
    let (x, v) = golden_max(|x| -f(x), a, b, tol);
    (x, -v)
}

/// Finds the root of `f` in [a, b] by bisection, given that f(a) and f(b) have opposite
/// signs (or one of them is zero).
pub(crate) fn bisect(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> f64 {
    let (mut a, mut b) = (a, b);
    let mut fa = f(a);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if (b - a).abs() <= tol || m == a || m == b {
            break;
        }
        let fm = f(m);
        if (fm < 0.0) == (fa < 0.0) {
            a = m;
            fa = fm;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

/// Maximizes `f` of two variables with the Nelder-Mead simplex method.
/// Returns (x, f(x)).
pub(crate) fn nelder_mead_max(
    mut f: impl FnMut([f64; 2]) -> f64,
    x0: [f64; 2],
    step: f64,
    xtol: f64,
    max_iter: usize,
) -> ([f64; 2], f64) {
    // Minimize g = −f.
    let mut s = [x0, [x0[0] + step, x0[1]], [x0[0], x0[1] + step]];
    let mut v = s.map(|p| -f(p));
    for _ in 0..max_iter {
        let mut idx = [0, 1, 2];
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        s = idx.map(|i| s[i]);
        v = idx.map(|i| v[i]);
        let size = (1..3)
            .map(|i| (s[i][0] - s[0][0]).abs().max((s[i][1] - s[0][1]).abs()))
            .fold(0.0, f64::max);
        if size < xtol {
            break;
        }
        let c = [(s[0][0] + s[1][0]) * 0.5, (s[0][1] + s[1][1]) * 0.5];
        let worst = s[2];
        let along = |t: f64| [c[0] + t * (worst[0] - c[0]), c[1] + t * (worst[1] - c[1])];
        let xr = along(-1.0);
        let fr = -f(xr);
        if fr < v[0] {
            let xe = along(-2.0);
            let fe = -f(xe);
            if fe < fr {
                s[2] = xe;
                v[2] = fe;
            } else {
                s[2] = xr;
                v[2] = fr;
            }
        } else if fr < v[1] {
            s[2] = xr;
            v[2] = fr;
        } else {
            let xc = if fr < v[2] { along(-0.5) } else { along(0.5) };
            let fc = -f(xc);
            if fc < v[2].min(fr) {
                s[2] = xc;
                v[2] = fc;
            } else {
                for i in 1..3 {
                    s[i] = [
                        s[0][0] + 0.5 * (s[i][0] - s[0][0]),
                        s[0][1] + 0.5 * (s[i][1] - s[0][1]),
                    ];
                    v[i] = -f(s[i]);
                }
            }
        }
    }
    let best = (0..3).min_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap_or(0);
    (s[best], -v[best])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_and_bisection() {
        let (x, v) = golden_max(|x| -(x - 0.3) * (x - 0.3) + 2.0, -1.0, 1.0, 1e-12);
        // Near a smooth maximum the location is only defined to about √ε.
        assert!((x - 0.3).abs() < 1e-7 && (v - 2.0).abs() < 1e-14);
        let (x, _) = golden_min(f64::cos, 2.0, 4.0, 1e-12);
        assert!((x - std::f64::consts::PI).abs() < 1e-7);
        let r = bisect(|x| x * x - 2.0, 0.0, 2.0, 1e-15);
        assert!((r - 2f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn nelder_mead_finds_peak() {
        let (x, v) = nelder_mead_max(
            |p| 5.0 - (p[0] - 1.0).powi(2) - 3.0 * (p[1] + 0.5).powi(2) - p[0] * p[1] * 0.1,
            [0.0, 0.0],
            0.1,
            1e-12,
            2000,
        );
        // Stationary point of the quadratic: solve the 2×2 gradient system.
        // ∂/∂x: −2(x−1) − 0.1y = 0, ∂/∂y: −6(y+0.5) − 0.1x = 0.
        let det = 2.0 * 6.0 - 0.01;
        let xs = (2.0 * 6.0 + 0.1 * 3.0) / det;
        let ys = (-0.1 * 2.0 - 2.0 * 3.0) / det;
        assert!(
            (x[0] - xs).abs() < 1e-8 && (x[1] - ys).abs() < 1e-8,
            "{x:?}"
        );
        assert!(v > 5.0);
    }
}
