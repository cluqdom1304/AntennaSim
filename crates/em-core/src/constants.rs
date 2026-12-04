//! Constantes físicas (CODATA 2022, SI) y utilidades de longitud de onda.

/// Velocidad de la luz en el vacío, m/s (exacta).
pub const C0: f64 = 299_792_458.0;

/// Permeabilidad magnética del vacío μ₀, H/m (CODATA 2022: 1,256 637 061 27(20)·10⁻⁶).
pub const MU0: f64 = 1.256_637_061_27e-6;

/// Permitividad eléctrica del vacío ε₀ = 1/(μ₀c²), F/m.
pub const EPS0: f64 = 1.0 / (MU0 * C0 * C0);

/// Impedancia característica del vacío η₀ = μ₀c, Ω.
pub const ETA0: f64 = MU0 * C0;

/// Constante de Euler-Mascheroni γ.
pub const EULER_GAMMA: f64 = 0.577_215_664_901_532_860_606_512_090_082_402_43;

/// Pulsación angular ω = 2πf, rad/s.
#[inline]
pub fn omega(freq_hz: f64) -> f64 {
    std::f64::consts::TAU * freq_hz
}

/// Longitud de onda en el vacío λ = c/f, m.
#[inline]
pub fn wavelength(freq_hz: f64) -> f64 {
    C0 / freq_hz
}

/// Número de onda en el vacío k = 2π/λ, rad/m.
#[inline]
pub fn wavenumber(freq_hz: f64) -> f64 {
    std::f64::consts::TAU * freq_hz / C0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codata_2022() {
        // Valores derivados publicados por CODATA 2022.
        assert!((EPS0 - 8.854_187_818_8e-12).abs() / EPS0 < 2e-11);
        assert!((ETA0 - 376.730_313_412).abs() / ETA0 < 2e-11);
        // Coherencia interna: c² μ₀ ε₀ = 1.
        assert!((C0 * C0 * MU0 * EPS0 - 1.0).abs() < 1e-15);
    }

    #[test]
    fn wavelength_and_wavenumber() {
        let f = 299_792_458.0; // λ = 1 m exactamente
        assert_eq!(wavelength(f), 1.0);
        assert!((wavenumber(f) - std::f64::consts::TAU).abs() < 1e-15);
        assert!((omega(1.0) - std::f64::consts::TAU).abs() < 1e-15);
    }
}
