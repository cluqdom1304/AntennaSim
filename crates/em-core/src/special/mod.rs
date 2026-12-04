//! Funciones especiales.
//!
//! - [`bessel`]: J₀, J₁, Y₀, Y₁, I₀, I₁ con argumento complejo.
//! - [`sici`]: integrales seno y coseno Si, Ci y Cin con argumento real.

pub mod bessel;
pub mod sici;

pub use bessel::{
    BesselJY01, bessel_i0, bessel_i0_over_i1, bessel_i0e, bessel_i1, bessel_i1e, bessel_j0,
    bessel_j1, bessel_jy01, bessel_y0, bessel_y1,
};
pub use sici::{SiCi, ci, cin, si, sici};
