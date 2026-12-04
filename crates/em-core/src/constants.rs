//! Physical constants (CODATA 2022, SI) and wavelength helpers.

/// Speed of light in vacuum, m/s (exact).
pub const C0: f64 = 299_792_458.0;

/// Vacuum magnetic permeability μ₀, H/m (CODATA 2022: 1.256 637 061 27(20)·10⁻⁶).
pub const MU0: f64 = 1.256_637_061_27e-6;

/// Vacuum electric permittivity ε₀ = 1/(μ₀c²), F/m.
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);

/// Characteristic impedance of vacuum η₀ = μ₀c, Ω.
pub const ETA0: f64 = MU0 * C0;

/// Euler-Mascheroni constant γ.
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_860_606_512_090_082_402_43;

/// Angular frequency ω = 2πf, rad/s.
#[inline]
pub fn omega(freq_hz: f64) -> f64 {
    std::f64::consts::TAU * freq_hz
}

/// Free-space wavelength λ = c/f, m.
#[inline]
pub fn wavelength(freq_hz: f64) -> f64 {
    C0 / freq_hz
}

/// Free-space wavenumber k = 2π/λ, rad/m.
#[inline]
pub fn wavenumber(freq_hz: f64) -> f64 {
    std::f64::consts::TAU * freq_hz / C0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codata_2022() {
        // Derived values published by CODATA 2022.
        assert!((EPS0 - 8.854_187_818_8e-12).abs() / EPS0 < 2e-11);
        assert!((ETA0 - 376.730_313_412).abs() / ETA0 < 2e-11);
        // Internal consistency: c² μ₀ ε₀ = 1.
        assert!((C0 * C0 * MU0 * EPS0 - 1.0).abs() < 1e-15);
    }

    #[test]
    fn wavelength_and_wavenumber() {
        let f = 299_792_458.0; // λ = 1 m exactly
        assert_eq!(wavelength(f), 1.0);
        assert!((wavenumber(f) - std::f64::consts::TAU).abs() < 1e-15);
        assert!((omega(1.0) - std::f64::consts::TAU).abs() < 1e-15);
    }
}
