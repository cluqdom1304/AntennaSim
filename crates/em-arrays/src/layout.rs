//! Element layouts, centred at the origin.

use em_core::Vec3;

/// `n` elements along the unit vector `axis`, `spacing` apart, centred at the origin.
pub fn linear(n: usize, spacing: f64, axis: Vec3) -> Vec<Vec3> {
    rectangular(n, 1, spacing, 0.0, axis, Vec3::ZERO)
}

/// Rectangular grid of `n1` × `n2` elements: `n1` along `axis1` with spacing `d1`, `n2`
/// along `axis2` with spacing `d2`, centred at the origin.
///
/// Element (i, j) has index `j * n1 + i`, consistent with
/// [`crate::excitation::progressive`].
pub fn rectangular(n1: usize, n2: usize, d1: f64, d2: f64, axis1: Vec3, axis2: Vec3) -> Vec<Vec3> {
    let c1 = 0.5 * (n1 as f64 - 1.0);
    let c2 = 0.5 * (n2 as f64 - 1.0);
    let mut out = Vec::with_capacity(n1 * n2);
    for j in 0..n2 {
        for i in 0..n1 {
            out.push(axis1 * ((i as f64 - c1) * d1) + axis2 * ((j as f64 - c2) * d2));
        }
    }
    out
}

/// `n` elements equally spaced on a circle of radius `radius` in the plane normal to
/// `normal`, the first one along `reference` (projected onto that plane).
pub fn circular(n: usize, radius: f64, normal: Vec3, reference: Vec3) -> Vec<Vec3> {
    let nrm = normal.normalized();
    let e1 = (reference - nrm * reference.dot(nrm)).normalized();
    let e2 = nrm.cross(e1);
    (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            let (s, c) = a.sin_cos();
            (e1 * c + e2 * s) * radius
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_are_centred() {
        let p = rectangular(4, 3, 0.5, 0.7, Vec3::X, Vec3::Y);
        assert_eq!(p.len(), 12);
        let c = p.iter().fold(Vec3::ZERO, |a, b| a + *b);
        assert!(c.norm() < 1e-14);
        assert!((p[1].x - p[0].x - 0.5).abs() < 1e-15);
        assert!((p[4].y - p[0].y - 0.7).abs() < 1e-15);
        let l = linear(5, 0.25, Vec3::Z);
        assert!((l[0].z + 0.5).abs() < 1e-15 && (l[4].z - 0.5).abs() < 1e-15);
        let c = circular(6, 2.0, Vec3::Z, Vec3::X);
        assert!((c[0] - Vec3::new(2.0, 0.0, 0.0)).norm() < 1e-15);
        assert!((c[3] - Vec3::new(-2.0, 0.0, 0.0)).norm() < 1e-14);
    }
}
