//! Números complejos y vectores 3D reales y complejos.

use std::ops::{Add, AddAssign, Mul, Neg, Sub};

pub use num_complex::Complex64 as C64;

/// Unidad imaginaria j.
pub const J: C64 = C64::new(0.0, 1.0);

/// Vector 3D real (posiciones, direcciones).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.x.hypot(self.y).hypot(self.z)
    }

    #[inline]
    pub fn normalized(self) -> Self {
        self * (1.0 / self.norm())
    }

    /// Vector unitario radial r̂(θ, φ).
    #[inline]
    pub fn r_hat(theta: f64, phi: f64) -> Self {
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi.sin_cos();
        Self::new(st * cp, st * sp, ct)
    }

    /// Vector unitario θ̂(θ, φ).
    #[inline]
    pub fn theta_hat(theta: f64, phi: f64) -> Self {
        let (st, ct) = theta.sin_cos();
        let (sp, cp) = phi.sin_cos();
        Self::new(ct * cp, ct * sp, -st)
    }

    /// Vector unitario φ̂(φ).
    #[inline]
    pub fn phi_hat(phi: f64) -> Self {
        let (sp, cp) = phi.sin_cos();
        Self::new(-sp, cp, 0.0)
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        v * self
    }
}

/// Vector 3D complejo (fasores de campo y corriente).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CVec3 {
    pub x: C64,
    pub y: C64,
    pub z: C64,
}

impl CVec3 {
    pub const ZERO: Self = Self::new(C64::ZERO, C64::ZERO, C64::ZERO);

    #[inline]
    pub const fn new(x: C64, y: C64, z: C64) -> Self {
        Self { x, y, z }
    }

    /// Vector real multiplicado por un escalar complejo.
    #[inline]
    pub fn from_real(v: Vec3, s: C64) -> Self {
        Self::new(s * v.x, s * v.y, s * v.z)
    }

    /// Producto escalar bilineal (sin conjugar): a·b = Σ aᵢbᵢ.
    #[inline]
    pub fn dot(self, o: Self) -> C64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    /// Producto escalar con un vector real.
    #[inline]
    pub fn dot_real(self, v: Vec3) -> C64 {
        self.x * v.x + self.y * v.y + self.z * v.z
    }

    /// Producto hermítico ⟨a, b⟩ = Σ conj(aᵢ)·bᵢ.
    #[inline]
    pub fn hdot(self, o: Self) -> C64 {
        self.x.conj() * o.x + self.y.conj() * o.y + self.z.conj() * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self::new(self.x.conj(), self.y.conj(), self.z.conj())
    }

    /// Norma hermítica √(Σ|aᵢ|²).
    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.x.norm_sqr() + self.y.norm_sqr() + self.z.norm_sqr()
    }

    /// Parte real (valor instantáneo en ωt = 0).
    #[inline]
    pub fn re(self) -> Vec3 {
        Vec3::new(self.x.re, self.y.re, self.z.re)
    }
}

impl Add for CVec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl AddAssign for CVec3 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl Sub for CVec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Neg for CVec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Mul<C64> for CVec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: C64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Mul<f64> for CVec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spherical_basis_is_orthonormal_and_right_handed() {
        for &(t, p) in &[
            (0.3, 0.1),
            (1.2, 2.5),
            (2.9, -1.0),
            (std::f64::consts::FRAC_PI_2, 0.0),
        ] {
            let r = Vec3::r_hat(t, p);
            let th = Vec3::theta_hat(t, p);
            let ph = Vec3::phi_hat(p);
            for v in [r, th, ph] {
                assert!((v.norm() - 1.0).abs() < 1e-15);
            }
            assert!(r.dot(th).abs() < 1e-15);
            assert!(r.dot(ph).abs() < 1e-15);
            assert!(th.dot(ph).abs() < 1e-15);
            // r̂ × θ̂ = φ̂
            let c = r.cross(th) - ph;
            assert!(c.norm() < 1e-15);
        }
    }

    #[test]
    fn complex_vector_products() {
        let a = CVec3::new(C64::new(1.0, 2.0), C64::new(0.0, -1.0), C64::new(3.0, 0.5));
        let b = CVec3::new(C64::new(-2.0, 1.0), C64::new(4.0, 0.0), C64::new(0.0, 1.0));
        // a × b es ortogonal (bilinealmente) a a y a b.
        let c = a.cross(b);
        assert!(c.dot(a).norm() < 1e-14);
        assert!(c.dot(b).norm() < 1e-14);
        // ⟨a, a⟩ = |a|²
        assert!((a.hdot(a).re - a.norm_sqr()).abs() < 1e-14);
        assert!(a.hdot(a).im.abs() < 1e-14);
        assert_eq!((a * J * J + a).norm(), 0.0);
    }
}
