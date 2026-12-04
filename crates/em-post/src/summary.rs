//! Pattern summary shared by every front end (CLI, viewer): directivity plus the analysis
//! of a standard set of cuts, including the E- and H-planes through the beam maximum.
//!
//! Having a single function decide *which* cuts are analysed and *how* is what guarantees
//! that the command line and the viewer report the same numbers for the same model.
//!
//! # E- and H-planes
//!
//! Following IEEE Std 145, the E-plane is the plane that contains the direction of maximum
//! radiation r̂₀ and the electric field there; the H-plane contains r̂₀ and the magnetic
//! field, i.e. it is perpendicular to the E-plane. Both are great circles through r̂₀.
//!
//! For a general (elliptical) polarization the field direction used is the major axis of
//! the polarization ellipse, **e** = Re(**F** e^{jα}) with α = −½ arg(**F**·**F**), which is
//! the field direction itself for linear polarization. The orientation of each plane is
//! fixed by a sign convention: the second basis vector points towards increasing θ (or
//! towards increasing φ when it is horizontal), so that positive cut angles move away from
//! the maximum in a predictable way.

use std::f64::consts::FRAC_PI_2;

use em_core::{C64, Vec3};

use crate::cut::{Cut, CutAnalysis, analyze_cut};
use crate::radiator::Radiator;
use crate::sphere::{Direction, DirectivityReport, directivity_report};

/// Which standard cut a [`NamedCut`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutRole {
    /// One of the fixed principal cuts (elevation φ = 0°, 90°; azimuth θ = 90°).
    Principal,
    /// Elevation or azimuth cut through the beam maximum, added when no principal cut
    /// contains it.
    ThroughMaximum,
    /// E-plane through the beam maximum.
    EPlane,
    /// H-plane through the beam maximum.
    HPlane,
}

/// An analysed cut with its display name.
#[derive(Debug, Clone)]
pub struct NamedCut {
    pub name: String,
    pub role: CutRole,
    pub analysis: CutAnalysis,
}

impl NamedCut {
    pub fn cut(&self) -> Cut {
        self.analysis.cut
    }
}

/// Directivity and the standard cut analyses of a radiator.
#[derive(Debug, Clone)]
pub struct PatternSummary {
    pub directivity: DirectivityReport,
    /// Principal cuts, cuts through the maximum (if needed), then the E- and H-planes.
    pub cuts: Vec<NamedCut>,
}

impl PatternSummary {
    /// Computes the summary, or `None` if the radiator radiates no power.
    pub fn compute<R: Radiator + ?Sized>(src: &R) -> Option<Self> {
        let directivity = directivity_report(src);
        if !(directivity.radiated_power > 0.0 && directivity.radiated_power.is_finite()) {
            return None;
        }
        let mut cuts: Vec<NamedCut> = [
            Cut::Elevation { phi: 0.0 },
            Cut::Elevation { phi: FRAC_PI_2 },
            Cut::Azimuth { theta: FRAC_PI_2 },
        ]
        .into_iter()
        .map(|c| named(src, c, CutRole::Principal))
        .collect();

        let best = cuts
            .iter()
            .map(|c| c.analysis.peak.intensity)
            .fold(0.0, f64::max);
        let dir = directivity.maximum.direction;
        if best < directivity.maximum.intensity * (1.0 - 1e-9) {
            cuts.push(named(
                src,
                Cut::Elevation { phi: dir.phi },
                CutRole::ThroughMaximum,
            ));
            cuts.push(named(
                src,
                Cut::Azimuth { theta: dir.theta },
                CutRole::ThroughMaximum,
            ));
        }

        let (e, h) = principal_planes(src, dir);
        cuts.push(NamedCut {
            name: "E-plane".into(),
            role: CutRole::EPlane,
            analysis: analyze_cut(src, e),
        });
        cuts.push(NamedCut {
            name: "H-plane".into(),
            role: CutRole::HPlane,
            analysis: analyze_cut(src, h),
        });
        Some(Self { directivity, cuts })
    }

    /// The E-plane cut.
    pub fn e_plane(&self) -> &NamedCut {
        self.role(CutRole::EPlane)
    }

    /// The H-plane cut.
    pub fn h_plane(&self) -> &NamedCut {
        self.role(CutRole::HPlane)
    }

    fn role(&self, role: CutRole) -> &NamedCut {
        self.cuts
            .iter()
            .find(|c| c.role == role)
            .expect("every summary has its E- and H-planes")
    }
}

fn named<R: Radiator + ?Sized>(src: &R, cut: Cut, role: CutRole) -> NamedCut {
    NamedCut {
        name: cut.label(),
        role,
        analysis: analyze_cut(src, cut),
    }
}

/// E-plane and H-plane cuts through the direction `max` (normally the beam maximum).
///
/// Both are [`Cut::Plane`] great circles with t = 0 at `max`. See the module documentation
/// for the definition and the orientation convention.
pub fn principal_planes<R: Radiator + ?Sized>(src: &R, max: Direction) -> (Cut, Cut) {
    let r0 = snap(max.r_hat());
    let theta_hat = Vec3::theta_hat(max.theta, max.phi);
    let phi_hat = Vec3::phi_hat(max.phi);

    let f = src.far_field(r0);
    // Major axis of the polarization ellipse: Re(F e^{jα}), α = −½ arg(F·F).
    let alpha = -0.5 * f.dot(f).arg();
    let mut e = (f * C64::from_polar(1.0, alpha)).re();
    e = e - r0 * e.dot(r0);
    if e.norm() <= 1e-12 * f.norm() || e.norm() == 0.0 {
        // No usable field direction (should not happen at a maximum): fall back to θ̂.
        e = theta_hat;
    }
    let e = snap(orient(e.normalized(), theta_hat, phi_hat));
    let h = snap(orient(r0.cross(e), theta_hat, phi_hat));
    (Cut::Plane { a: r0, b: e }, Cut::Plane { a: r0, b: h })
}

/// Sets round-off components of a unit vector to exactly zero, so that a plane through
/// the horizon of a ground-plane radiator (r̂ ⟂ ẑ) stays exactly at z = 0 instead of
/// dipping below the domain boundary by 10⁻¹⁷.
fn snap(v: Vec3) -> Vec3 {
    let c = |x: f64| if x.abs() < 1e-14 { 0.0 } else { x };
    Vec3::new(c(v.x), c(v.y), c(v.z))
}

/// Flips `v` so that it points towards increasing θ, or towards increasing φ when it is
/// (numerically) horizontal.
fn orient(v: Vec3, theta_hat: Vec3, phi_hat: Vec3) -> Vec3 {
    let t = v.dot(theta_hat);
    let flip = if t.abs() > 1e-9 {
        t < 0.0
    } else {
        v.dot(phi_hat) < 0.0
    };
    if flip { -v } else { v }
}
