//! Excitation laws.

use em_core::{C64, Vec3};

/// Progressive phase on an `n1` × `n2` grid: w(i, j) = e^{j(i β₁ + j β₂)}, radians.
/// Same element order as [`crate::layout::rectangular`].
pub fn progressive(n1: usize, n2: usize, beta1: f64, beta2: f64) -> Vec<C64> {
    let mut out = Vec::with_capacity(n1 * n2);
    for j in 0..n2 {
        for i in 0..n1 {
            out.push(C64::from_polar(1.0, i as f64 * beta1 + j as f64 * beta2));
        }
    }
    out
}

/// Phases that steer the main beam of any layout towards `direction`:
/// wₙ = e^{−jk r̂₀·**r**ₙ}, so that every term of the array factor is in phase at r̂₀.
pub fn steering(k: f64, positions: &[Vec3], direction: Vec3) -> Vec<C64> {
    let d = direction.normalized();
    positions
        .iter()
        .map(|p| C64::from_polar(1.0, -k * d.dot(*p)))
        .collect()
}

/// Progressive phase that steers a linear array of spacing `spacing` to the angle `angle`
/// measured from the array axis: β = −kd cos(angle). Broadside is angle = 90°,
/// endfire angle = 0°.
pub fn steering_phase(k: f64, spacing: f64, angle: f64) -> f64 {
    -k * spacing * angle.cos()
}
