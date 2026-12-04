//! E- and H-planes of `PatternSummary` on synthetic patterns with closed-form beamwidths.

use em_core::constants::{C0, ETA0};
use em_core::{C64, CVec3, Vec3};
use em_post::{Cut, CutRole, Direction, Domain, PatternSummary, Radiator, principal_planes};

/// Upper-hemisphere beam towards +z, polarized along x at boresight:
/// **F** = (x̂ − (x̂·r̂) r̂) zⁿ. In the xz-plane |**F**|² = cos^{2n+2} t; in the yz-plane
/// |**F**|² = cos^{2n} t. So the E-plane (xz) is narrower than the H-plane (yz).
struct EllipticalBeam {
    n: i32,
}

impl Radiator for EllipticalBeam {
    fn frequency(&self) -> f64 {
        C0
    }
    fn far_field(&self, r: Vec3) -> CVec3 {
        let t = Vec3::X - r * r.x;
        let amp = (2.0 * ETA0).sqrt() * r.z.max(0.0).powi(self.n);
        CVec3::from_real(t, C64::new(amp, 0.0))
    }
    fn extent(&self) -> f64 {
        self.n as f64
    }
    fn domain(&self) -> Domain {
        Domain::UpperHemisphere
    }
}

/// Half-power beamwidth of U = cosᵐ t: 2 acos(2^{−1/m}).
fn hpbw_cos_power(m: f64) -> f64 {
    2.0 * 0.5f64.powf(1.0 / m).acos()
}

#[test]
fn e_and_h_planes_of_an_elliptical_beam() {
    for n in [1, 2, 5] {
        let src = EllipticalBeam { n };
        let s = PatternSummary::compute(&src).unwrap();
        let (Cut::Plane { a, b: be }, Cut::Plane { b: bh, .. }) =
            (s.e_plane().cut(), s.h_plane().cut())
        else {
            panic!("E- and H-planes must be great circles");
        };
        // Through the maximum (+z), E along x, H along y.
        assert!((a - Vec3::Z).norm() < 1e-6, "{a:?}");
        assert!(be.x.abs() > 1.0 - 1e-9, "{be:?}");
        assert!(bh.y.abs() > 1.0 - 1e-9, "{bh:?}");

        let e = s.e_plane().analysis.hpbw.unwrap();
        let h = s.h_plane().analysis.hpbw.unwrap();
        let e_ref = hpbw_cos_power(f64::from(2 * n + 2));
        let h_ref = hpbw_cos_power(f64::from(2 * n));
        assert!((e - e_ref).abs() < 1e-8, "n={n}: E {e} vs {e_ref}");
        assert!((h - h_ref).abs() < 1e-8, "n={n}: H {h} vs {h_ref}");
        // The peak of each plane is the maximum itself, at t = 0.
        assert!(s.e_plane().analysis.peak.angle.abs() < 1e-6);
        assert!(s.h_plane().analysis.peak.angle.abs() < 1e-6);
    }
}

/// Short vertical monopole over a ground plane: **F** = θ̂ sin θ for z ≥ 0.
struct ShortMonopole;

impl Radiator for ShortMonopole {
    fn frequency(&self) -> f64 {
        C0
    }
    fn far_field(&self, r: Vec3) -> CVec3 {
        let d = Direction::from_vector(r);
        CVec3::from_real(
            Vec3::theta_hat(d.theta, d.phi),
            C64::new(d.theta.sin(), 0.0),
        )
    }
    fn extent(&self) -> f64 {
        0.0
    }
    fn domain(&self) -> Domain {
        Domain::UpperHemisphere
    }
}

#[test]
fn h_plane_on_the_ground_is_omnidirectional() {
    // The maximum is on the horizon: the H-plane is the ground plane itself, which must be
    // evaluated on the right side of the domain boundary (z = 0 exactly, not −10⁻¹⁷).
    let s = PatternSummary::compute(&ShortMonopole).unwrap();
    assert!(s.h_plane().analysis.flat);
    let e = &s.e_plane().analysis;
    assert!(!e.flat);
    // E-plane: U ∝ cos² t above ground, zero below: half power at 45° above the horizon,
    // and the lobe ends at the ground (t = 0).
    assert!(
        (e.hpbw.unwrap().to_degrees() - 45.0).abs() < 1e-6,
        "{:?}",
        e.hpbw
    );
}

#[test]
fn plane_orientation_convention() {
    // z-directed field at the horizon (φ = 30°): E-plane vertical, H-plane horizontal, with
    // the second vectors along +θ̂ and +φ̂ respectively.
    let dir = Direction::new(std::f64::consts::FRAC_PI_2, 30f64.to_radians());
    struct Dip;
    impl Radiator for Dip {
        fn frequency(&self) -> f64 {
            C0
        }
        fn far_field(&self, r: Vec3) -> CVec3 {
            CVec3::from_real(Vec3::Z - r * r.z, C64::new(1.0, 0.0))
        }
        fn extent(&self) -> f64 {
            0.0
        }
    }
    let (Cut::Plane { b: e, .. }, Cut::Plane { b: h, .. }) = principal_planes(&Dip, dir) else {
        unreachable!()
    };
    assert!((e - Vec3::theta_hat(dir.theta, dir.phi)).norm() < 1e-12);
    assert!((h - Vec3::phi_hat(dir.phi)).norm() < 1e-12);
}

#[test]
fn summary_roles() {
    let s = PatternSummary::compute(&EllipticalBeam { n: 2 }).unwrap();
    let roles: Vec<CutRole> = s.cuts.iter().map(|c| c.role).collect();
    assert_eq!(
        roles,
        [
            CutRole::Principal,
            CutRole::Principal,
            CutRole::Principal,
            CutRole::EPlane,
            CutRole::HPlane
        ]
    );
}
