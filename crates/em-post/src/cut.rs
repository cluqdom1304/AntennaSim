//! Pattern cuts: sampling and beam analysis (HPBW, FNBW, main and side lobes).
//!
//! A cut is a closed circle of directions parametrized by an angle t:
//!
//! - [`Cut::Elevation`] at azimuth φ₀ is the great circle through both poles,
//!   r̂(t) = cos t ẑ + sin t (cos φ₀ x̂ + sin φ₀ ŷ), t ∈ [−180°, 180°). For t ≥ 0 it is
//!   θ = t at φ₀; for t < 0 it is θ = −t at φ₀ + 180°.
//! - [`Cut::Azimuth`] at θ₀ is the cone θ = θ₀, with t = φ ∈ [0°, 360°).
//! - [`Cut::Plane`] is any great circle r̂(t) = cos t **a** + sin t **b**, with **a** ⟂ **b**
//!   unit vectors and t ∈ [−180°, 180°). The E- and H-planes of
//!   [`crate::summary::principal_planes`] are of this kind, with t = 0 at the beam maximum.
//!
//! The analysis samples the cut densely (≥ 7200 points, more for electrically large
//! sources), then refines every feature: maxima and minima by golden-section search and
//! half-power crossings by bisection.

use std::f64::consts::{PI, TAU};

use em_core::Vec3;

use crate::optimize::{bisect, golden_max, golden_min};
use crate::radiator::{Radiator, radiation_intensity};
use crate::sphere::{Direction, band_limit};

/// A pattern cut.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Cut {
    /// Great circle through the poles at azimuth `phi` (radians).
    Elevation { phi: f64 },
    /// Cone of constant polar angle `theta` (radians).
    Azimuth { theta: f64 },
    /// Great circle through the orthonormal vectors `a` (t = 0) and `b` (t = 90°).
    Plane { a: Vec3, b: Vec3 },
}

impl Cut {
    /// Unit direction for the cut angle `t` (radians).
    pub fn r_hat(self, t: f64) -> Vec3 {
        match self {
            Cut::Elevation { phi } => {
                let (st, ct) = t.sin_cos();
                let (sp, cp) = phi.sin_cos();
                Vec3::new(st * cp, st * sp, ct)
            }
            Cut::Azimuth { theta } => Vec3::r_hat(theta, t),
            Cut::Plane { a, b } => {
                let (st, ct) = t.sin_cos();
                a * ct + b * st
            }
        }
    }

    /// Spherical direction for the cut angle `t`.
    pub fn direction(self, t: f64) -> Direction {
        Direction::from_vector(self.r_hat(t))
    }

    /// First angle of the canonical range: −π for elevation cuts, 0 for azimuth cuts.
    pub fn start(self) -> f64 {
        match self {
            Cut::Elevation { .. } | Cut::Plane { .. } => -PI,
            Cut::Azimuth { .. } => 0.0,
        }
    }

    /// Wraps an angle to the canonical range of the cut.
    pub fn wrap(self, t: f64) -> f64 {
        let s = self.start();
        s + (t - s).rem_euclid(TAU)
    }

    /// Short human-readable label, e.g. `elevation φ=0°`.
    pub fn label(self) -> String {
        match self {
            Cut::Elevation { phi } => format!("elevation φ={}°", fmt_deg(phi)),
            Cut::Azimuth { theta } => format!("azimuth θ={}°", fmt_deg(theta)),
            Cut::Plane { a, b } => {
                let n = a.cross(b);
                format!("plane ⟂ ({:.3}, {:.3}, {:.3})", n.x, n.y, n.z)
            }
        }
    }
}

fn fmt_deg(rad: f64) -> String {
    let d = rad.to_degrees();
    if (d - d.round()).abs() < 1e-9 {
        format!("{}", d.round())
    } else {
        format!("{d:.2}")
    }
}

/// One sample of a cut.
#[derive(Debug, Clone, Copy)]
pub struct CutSample {
    /// Cut angle t, radians (canonical range).
    pub angle: f64,
    pub direction: Direction,
    /// Radiation intensity U, W/sr.
    pub intensity: f64,
}

/// Samples `n` equally spaced points of the cut over its canonical range.
pub fn sample_cut<R: Radiator + ?Sized>(src: &R, cut: Cut, n: usize) -> Vec<CutSample> {
    let h = TAU / n as f64;
    (0..n)
        .map(|i| {
            let t = cut.start() + i as f64 * h;
            let r = cut.r_hat(t);
            CutSample {
                angle: t,
                direction: Direction::from_vector(r),
                intensity: radiation_intensity(src, r),
            }
        })
        .collect()
}

/// A lobe (local maximum) of a cut.
#[derive(Debug, Clone, Copy)]
pub struct Lobe {
    /// Cut angle of the maximum, radians (canonical range).
    pub angle: f64,
    /// Radiation intensity at the maximum, W/sr.
    pub intensity: f64,
    /// Level relative to the cut's peak, dB (≤ 0).
    pub relative_db: f64,
}

/// Result of [`analyze_cut`].
#[derive(Debug, Clone)]
pub struct CutAnalysis {
    pub cut: Cut,
    /// Global maximum of the cut. Its angle is arbitrary when the cut is flat.
    pub peak: Lobe,
    /// The pattern is constant along the cut (relative variation ≤ 10⁻⁹), e.g. the
    /// azimuth plane of a vertical dipole.
    pub flat: bool,
    /// Half-power beamwidth of the lobe containing the peak, radians. `None` if the
    /// pattern never drops 3 dB below the peak in this cut (e.g. omnidirectional).
    pub hpbw: Option<f64>,
    /// Width between the first minima on either side of the peak, radians. `None` if the
    /// cut is flat.
    pub fnbw: Option<f64>,
    /// Lobes within 0.001 dB of the peak (several for symmetric patterns or grating lobes).
    pub main_lobes: Vec<Lobe>,
    /// The remaining lobes, sorted from highest to lowest.
    pub side_lobes: Vec<Lobe>,
}

impl CutAnalysis {
    /// Level of the highest side lobe relative to the peak, dB.
    pub fn side_lobe_level_db(&self) -> Option<f64> {
        self.side_lobes.first().map(|l| l.relative_db)
    }
}

/// Lobes closer than this to the peak count as main lobes (0.001 dB).
const MAIN_LOBE_RATIO: f64 = 0.999_769_768_7;

/// Number of samples used to analyse a cut of `src`.
fn cut_resolution<R: Radiator + ?Sized>(src: &R) -> usize {
    7200.max(32 * band_limit(src))
}

/// Analyses a cut: peak, HPBW, FNBW and lobes.
pub fn analyze_cut<R: Radiator + ?Sized>(src: &R, cut: Cut) -> CutAnalysis {
    let n = cut_resolution(src);
    let h = TAU / n as f64;
    let t0 = cut.start();
    let tt = |i: isize| t0 + i as f64 * h;
    let u = |t: f64| radiation_intensity(src, cut.r_hat(t));
    let vals: Vec<f64> = (0..n as isize).map(|i| u(tt(i))).collect();
    let at = |i: isize| vals[i.rem_euclid(n as isize) as usize];
    let tol = 1e-12;

    let imax = (0..n)
        .max_by(|&a, &b| vals[a].total_cmp(&vals[b]))
        .unwrap_or(0) as isize;
    let refine_max = |i: isize| {
        let (t, v) = golden_max(u, tt(i - 1), tt(i + 1), tol);
        if v >= at(i) { (t, v) } else { (tt(i), at(i)) }
    };
    let (tp, up) = refine_max(imax);
    let umin = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let lobe = |t: f64, v: f64| Lobe {
        angle: cut.wrap(t),
        intensity: v,
        relative_db: if up > 0.0 {
            10.0 * (v / up).log10()
        } else {
            0.0
        },
    };
    let peak = lobe(tp, up);

    let flat = up <= 0.0 || (up - umin) <= 1e-9 * up;
    if flat {
        return CutAnalysis {
            cut,
            peak,
            flat: true,
            hpbw: None,
            fnbw: None,
            main_lobes: vec![peak],
            side_lobes: Vec::new(),
        };
    }

    let ni = n as isize;

    // Half-power beamwidth: walk away from the peak until U < U_max/2, then bisect.
    let hpbw = if umin >= 0.5 * up {
        None
    } else {
        let half = |t: f64| u(t) - 0.5 * up;
        let right = (imax + 1..imax + ni)
            .find(|&i| at(i) < 0.5 * up)
            .map(|i| bisect(half, tt(i - 1), tt(i), tol));
        let left = (imax - ni + 1..imax)
            .rev()
            .find(|&i| at(i) < 0.5 * up)
            .map(|i| bisect(half, tt(i), tt(i + 1), tol));
        match (left, right) {
            (Some(l), Some(r)) => Some(r - l),
            _ => None,
        }
    };

    // First minima on either side of the peak. A minimum that is an exact zero may be the
    // edge of a region with no field (below a ground plane): locate that edge by bisection
    // between the last non-zero sample and the first zero one.
    let sign = |t: f64| if u(t) > 0.0 { 1.0 } else { -1.0 };
    let right_min = (imax + 1..imax + ni)
        .find(|&i| at(i) <= at(i - 1) && at(i) <= at(i + 1))
        .map(|i| {
            if at(i) == 0.0 {
                bisect(sign, tt(i - 1), tt(i), tol)
            } else {
                golden_min(u, tt(i - 1), tt(i + 1), tol).0
            }
        });
    let left_min = (imax - ni + 1..imax)
        .rev()
        .find(|&i| at(i) <= at(i + 1) && at(i) <= at(i - 1))
        .map(|i| {
            if at(i) == 0.0 {
                bisect(sign, tt(i), tt(i + 1), tol)
            } else {
                golden_min(u, tt(i - 1), tt(i + 1), tol).0
            }
        });
    let fnbw = match (left_min, right_min) {
        (Some(l), Some(r)) if r > l => Some(r - l),
        _ => None,
    };

    // Lobes: strict rise on the left avoids counting plateaus twice.
    let mut main_lobes = Vec::new();
    let mut side_lobes = Vec::new();
    for i in 0..ni {
        if at(i) > at(i - 1) && at(i) >= at(i + 1) {
            let (t, v) = refine_max(i);
            if v < 1e-12 * up {
                continue; // numerical noise inside a null
            }
            if v >= MAIN_LOBE_RATIO * up {
                main_lobes.push(lobe(t, v));
            } else {
                side_lobes.push(lobe(t, v));
            }
        }
    }
    if main_lobes.is_empty() {
        main_lobes.push(peak);
    }
    main_lobes.sort_by(|a, b| a.angle.total_cmp(&b.angle));
    side_lobes.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));

    CutAnalysis {
        cut,
        peak,
        flat: false,
        hpbw,
        fnbw,
        main_lobes,
        side_lobes,
    }
}
