//! Viewer model, independent of the interface: slider parameters, the radiator they
//! describe, the equivalent `antennasim` command and the computed results.
//!
//! The model is built with exactly the same arithmetic as `antennasim array` (same default
//! frequency, same unit conversions, same layout and excitation functions), and the numbers
//! come from [`em_post::PatternSummary`], the function the CLI prints. That is what makes
//! the values shown in the viewer equal to those of the CLI; the `gui_parity` test of
//! `app-cli` checks it by running the binary with [`Params::cli_args`].

use std::f64::consts::TAU;

use em_analytic::{CurrentDistribution, Isotropic, LinearDipole};
use em_arrays::{ArrayFactor, PhasedArray, excitation, layout};
use em_core::Vec3;
use em_core::constants::C0;
use em_post::{Cut, CutAnalysis, PatternSummary, Radiator, power_db, sample_cut};
use rayon::prelude::*;

/// Frequency used by the viewer: the CLI default (`299.792458MHz`, so λ = 1 m), computed
/// the same way the CLI parses it.
pub const FREQUENCY_HZ: f64 = 299.792458 * 1e6;

/// Free-space wavelength at [`FREQUENCY_HZ`], m.
pub fn wavelength() -> f64 {
    C0 / FREQUENCY_HZ
}

/// Slider ranges.
pub const MAX_ELEMENTS: usize = 16;
pub const LENGTH_RANGE: (f64, f64) = (0.01, 2.0);
pub const SPACING_RANGE: (f64, f64) = (0.05, 2.0);

/// Array element, with the names of `antennasim array --element`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    Isotropic,
    Hertzian,
    Short,
    Dipole,
}

impl Element {
    pub const ALL: [Element; 4] = [
        Element::Dipole,
        Element::Short,
        Element::Hertzian,
        Element::Isotropic,
    ];

    pub fn cli_name(self) -> &'static str {
        match self {
            Element::Isotropic => "isotropic",
            Element::Hertzian => "hertzian",
            Element::Short => "short",
            Element::Dipole => "dipole",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Element::Isotropic => "Isotropic source",
            Element::Hertzian => "Hertzian dipole (uniform I)",
            Element::Short => "Short dipole (triangular I)",
            Element::Dipole => "Dipole (sinusoidal I)",
        }
    }

    /// Whether the element has a length (everything but the isotropic source).
    pub fn has_length(self) -> bool {
        self != Element::Isotropic
    }
}

/// A coordinate axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    pub const ALL: [Axis; 3] = [Axis::X, Axis::Y, Axis::Z];

    pub fn letter(self) -> &'static str {
        match self {
            Axis::X => "x",
            Axis::Y => "y",
            Axis::Z => "z",
        }
    }

    pub fn vector(self) -> Vec3 {
        match self {
            Axis::X => Vec3::X,
            Axis::Y => Vec3::Y,
            Axis::Z => Vec3::Z,
        }
    }
}

/// Plane of the element grid; the first axis is the direction of `n1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridPlane {
    Xy,
    Yz,
    Zx,
}

impl GridPlane {
    pub const ALL: [GridPlane; 3] = [GridPlane::Xy, GridPlane::Yz, GridPlane::Zx];

    pub fn cli_name(self) -> &'static str {
        match self {
            GridPlane::Xy => "xy",
            GridPlane::Yz => "yz",
            GridPlane::Zx => "zx",
        }
    }

    pub fn axes(self) -> (Axis, Axis) {
        match self {
            GridPlane::Xy => (Axis::X, Axis::Y),
            GridPlane::Yz => (Axis::Y, Axis::Z),
            GridPlane::Zx => (Axis::Z, Axis::X),
        }
    }
}

/// Everything the sliders control. Lengths in wavelengths, phases in degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    pub element: Element,
    /// Element length, λ.
    pub length: f64,
    pub axis: Axis,
    pub plane: GridPlane,
    pub n1: usize,
    pub n2: usize,
    /// Spacings, λ.
    pub d1: f64,
    pub d2: f64,
    /// Progressive phases, degrees.
    pub beta1: f64,
    pub beta2: f64,
}

impl Default for Params {
    /// The defaults of `antennasim array`: four vertical λ/2 dipoles λ/2 apart along x.
    fn default() -> Self {
        Self {
            element: Element::Dipole,
            length: 0.5,
            axis: Axis::Z,
            plane: GridPlane::Xy,
            n1: 4,
            n2: 1,
            d1: 0.5,
            d2: 0.5,
            beta1: 0.0,
            beta2: 0.0,
        }
    }
}

/// A radiator the worker threads can share.
pub type SharedRadiator = Box<dyn Radiator + Send + Sync>;

impl Params {
    /// Element positions, m.
    pub fn positions(&self) -> Vec<Vec3> {
        let lambda = wavelength();
        let (a1, a2) = self.plane.axes();
        layout::rectangular(
            self.n1,
            self.n2,
            self.d1 * lambda,
            self.d2 * lambda,
            a1.vector(),
            a2.vector(),
        )
    }

    /// The array, built exactly as `antennasim array` builds it.
    pub fn radiator(&self) -> PhasedArray<SharedRadiator> {
        let lambda = wavelength();
        let weights = excitation::progressive(
            self.n1,
            self.n2,
            self.beta1.to_radians(),
            self.beta2.to_radians(),
        );
        let af = ArrayFactor::new(FREQUENCY_HZ, self.positions(), weights);
        let element: SharedRadiator = match self.element {
            Element::Isotropic => Box::new(Isotropic::new(FREQUENCY_HZ)),
            Element::Hertzian | Element::Short | Element::Dipole => {
                let dist = match self.element {
                    Element::Hertzian => CurrentDistribution::Uniform,
                    Element::Short => CurrentDistribution::Triangular,
                    _ => CurrentDistribution::Sinusoidal,
                };
                Box::new(
                    LinearDipole::new(FREQUENCY_HZ, self.length * lambda, dist)
                        .with_axis(self.axis.vector()),
                )
            }
        };
        PhasedArray::new(element, af)
    }

    /// Arguments of the equivalent `antennasim` command (without the program name).
    ///
    /// Numbers are written with Rust's shortest round-trip formatting, so the CLI parses
    /// back exactly the same `f64` values.
    pub fn cli_args(&self) -> Vec<String> {
        let mut a: Vec<String> = vec![
            "array".into(),
            "--element".into(),
            self.element.cli_name().into(),
        ];
        if self.element.has_length() {
            a.extend([
                "--length".into(),
                self.length.to_string(),
                "--axis".into(),
                self.axis.letter().into(),
            ]);
        }
        a.extend([
            "--plane".into(),
            self.plane.cli_name().into(),
            "--n1".into(),
            self.n1.to_string(),
            "--n2".into(),
            self.n2.to_string(),
            "--d1".into(),
            self.d1.to_string(),
            "--d2".into(),
            self.d2.to_string(),
            "--beta1".into(),
            self.beta1.to_string(),
            "--beta2".into(),
            self.beta2.to_string(),
        ]);
        a
    }

    /// Parses the options of `antennasim array` that the viewer supports (the inverse of
    /// [`Params::cli_args`]); a leading `array` is accepted. Lengths are in wavelengths,
    /// without units. Values are clamped to the slider ranges.
    pub fn from_cli_args<S: AsRef<str>>(args: &[S]) -> Result<Self, String> {
        let mut p = Params::default();
        let mut it = args.iter().map(AsRef::as_ref).peekable();
        if it.peek() == Some(&"array") {
            it.next();
        }
        while let Some(flag) = it.next() {
            let value = it
                .next()
                .ok_or_else(|| format!("missing value after {flag}"))?;
            let num = || {
                value
                    .trim_end_matches(['λ'])
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number '{value}' for {flag}"))
            };
            let count = || {
                value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid count '{value}' for {flag}"))
            };
            match flag {
                "--element" => {
                    p.element = Element::ALL
                        .into_iter()
                        .find(|e| e.cli_name() == value)
                        .ok_or_else(|| format!("unknown element '{value}'"))?;
                }
                "--axis" => {
                    p.axis = Axis::ALL
                        .into_iter()
                        .find(|a| a.letter() == value)
                        .ok_or_else(|| {
                            format!("the viewer supports --axis x, y or z, not '{value}'")
                        })?;
                }
                "--plane" => {
                    p.plane = GridPlane::ALL
                        .into_iter()
                        .find(|g| g.cli_name() == value)
                        .ok_or_else(|| {
                            format!("the viewer supports --plane xy, yz or zx, not '{value}'")
                        })?;
                }
                "--length" => p.length = num()?.clamp(LENGTH_RANGE.0, LENGTH_RANGE.1),
                "--n1" => p.n1 = count()?.clamp(1, MAX_ELEMENTS),
                "--n2" => p.n2 = count()?.clamp(1, MAX_ELEMENTS),
                "--d1" => p.d1 = num()?.clamp(SPACING_RANGE.0, SPACING_RANGE.1),
                "--d2" => p.d2 = num()?.clamp(SPACING_RANGE.0, SPACING_RANGE.1),
                "--beta1" => p.beta1 = num()?.clamp(-180.0, 180.0),
                "--beta2" => p.beta2 = num()?.clamp(-180.0, 180.0),
                _ => return Err(format!("the viewer does not support the option '{flag}'")),
            }
        }
        Ok(p)
    }

    /// The equivalent command line, ready to paste in a terminal.
    pub fn cli_command(&self) -> String {
        format!("antennasim {}", self.cli_args().join(" "))
    }

    /// Wire segments of the elements, in wavelengths (empty for isotropic sources).
    pub fn wires(&self) -> Vec<(Vec3, Vec3)> {
        if !self.element.has_length() {
            return Vec::new();
        }
        let lambda = wavelength();
        let half = self.axis.vector() * (0.5 * self.length);
        self.positions()
            .into_iter()
            .map(|p| {
                let c = p * (1.0 / lambda);
                (c - half, c + half)
            })
            .collect()
    }

    /// Element centres, in wavelengths.
    pub fn centres(&self) -> Vec<Vec3> {
        let lambda = wavelength();
        self.positions()
            .into_iter()
            .map(|p| p * (1.0 / lambda))
            .collect()
    }

    /// Radius of the smallest origin-centred sphere that contains the antenna, λ.
    pub fn extent(&self) -> f64 {
        let half = if self.element.has_length() {
            0.5 * self.length
        } else {
            0.0
        };
        self.centres().iter().map(|c| c.norm()).fold(0.0, f64::max) + half
    }

    /// Physical warnings about the configuration.
    pub fn warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        if self.element.has_length() {
            let (a1, a2) = self.plane.axes();
            for (a, n, d) in [(a1, self.n1, self.d1), (a2, self.n2, self.d2)] {
                if a == self.axis && n > 1 && d < self.length {
                    w.push(format!(
                        "collinear elements overlap along {} (spacing < length)",
                        a.letter()
                    ));
                }
            }
            match self.element {
                Element::Hertzian if self.length > 0.1 => {
                    w.push("uniform current is unrealistic for L > λ/10".into());
                }
                Element::Short if self.length > 0.2 => {
                    w.push("triangular current is unrealistic for L > λ/5".into());
                }
                _ => {}
            }
        }
        w
    }
}

/// Resolution of the 3D pattern grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridQuality {
    /// Down to 0.5° (up to 361 × 720 directions): the resting view.
    Full,
    /// Down to 1.25° (up to 145 × 288 directions), about 6× cheaper for large arrays:
    /// used while a slider is being dragged.
    Preview,
}

impl GridQuality {
    pub fn max_phi(self) -> usize {
        match self {
            GridQuality::Full => 720,
            GridQuality::Preview => 288,
        }
    }
}

/// Far-field directivity on a regular (θ, φ) grid, for the 3D view.
#[derive(Debug, Clone)]
pub struct PatternGrid {
    /// Number of θ samples, including both poles.
    pub n_theta: usize,
    /// Number of φ samples over [0, 2π).
    pub n_phi: usize,
    /// Radiation intensity relative to the grid maximum, dB, row-major in θ.
    pub relative_db: Vec<f32>,
}

impl PatternGrid {
    /// Samples U on a grid fine enough for the electrical size of `src` (at least four
    /// samples per lobe, at least 2° and at most `quality.max_phi()` samples per turn), in
    /// parallel.
    pub fn compute<R: Radiator + Sync + ?Sized>(src: &R, quality: GridQuality) -> Self {
        let lobes = (2.0 * src.wavenumber() * src.extent()).ceil() as usize;
        let n_phi = (4 * lobes).clamp(180, quality.max_phi());
        let n_theta = n_phi / 2 + 1;
        let u: Vec<f64> = (0..n_theta)
            .into_par_iter()
            .flat_map_iter(|i| {
                let theta = std::f64::consts::PI * i as f64 / (n_theta - 1) as f64;
                (0..n_phi).map(move |j| {
                    let phi = TAU * j as f64 / n_phi as f64;
                    em_post::radiation_intensity(src, Vec3::r_hat(theta, phi))
                })
            })
            .collect();
        let umax = u.iter().copied().fold(0.0, f64::max);
        let relative_db = u
            .iter()
            .map(|&v| {
                if umax > 0.0 {
                    power_db(v / umax) as f32
                } else {
                    -300.0
                }
            })
            .collect();
        Self {
            n_theta,
            n_phi,
            relative_db,
        }
    }
}

/// Beam figures of one principal plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneStats {
    pub flat: bool,
    pub beams: usize,
    pub hpbw_deg: Option<f64>,
    pub fnbw_deg: Option<f64>,
    pub sll_db: Option<f64>,
}

impl PlaneStats {
    fn from_analysis(a: &CutAnalysis) -> Self {
        Self {
            flat: a.flat,
            beams: a.main_lobes.len(),
            hpbw_deg: a.hpbw.map(f64::to_degrees),
            fnbw_deg: a.fnbw.map(f64::to_degrees),
            sll_db: a.side_lobe_level_db(),
        }
    }
}

/// A sampled principal-plane cut for the polar plots.
#[derive(Debug, Clone)]
pub struct PolarCut {
    pub cut: Cut,
    /// (angle from the beam maximum, rad; directivity, dBi).
    pub samples: Vec<(f64, f64)>,
}

/// Number of samples of each polar plot (0.5°).
pub const POLAR_SAMPLES: usize = 720;

/// The numbers shown in the panel and the polar plots.
#[derive(Debug, Clone)]
pub struct ViewSummary {
    pub radiated_power: f64,
    pub directivity: f64,
    pub directivity_dbi: f64,
    pub theta_deg: f64,
    pub phi_deg: f64,
    pub e: PlaneStats,
    pub h: PlaneStats,
    pub e_polar: PolarCut,
    pub h_polar: PolarCut,
}

impl ViewSummary {
    /// Computes the summary with [`PatternSummary`], the same function the CLI uses.
    pub fn compute<R: Radiator + ?Sized>(src: &R) -> Option<Self> {
        let s = PatternSummary::compute(src)?;
        let d = s.directivity;
        let polar = |c: Cut| PolarCut {
            cut: c,
            samples: sample_cut(src, c, POLAR_SAMPLES)
                .into_iter()
                .map(|p| (p.angle, power_db(d.directivity_for(p.intensity))))
                .collect(),
        };
        Some(Self {
            radiated_power: d.radiated_power,
            directivity: d.directivity,
            directivity_dbi: d.directivity_dbi(),
            theta_deg: d.maximum.direction.theta_deg(),
            phi_deg: d.maximum.direction.phi_deg(),
            e: PlaneStats::from_analysis(&s.e_plane().analysis),
            h: PlaneStats::from_analysis(&s.h_plane().analysis),
            e_polar: polar(s.e_plane().cut()),
            h_polar: polar(s.h_plane().cut()),
        })
    }
}

/// Formats an optional angle or level as the CLI table does: three decimals, or "—".
pub fn fmt3(v: Option<f64>) -> String {
    match v {
        None => "—".into(),
        Some(x) if x.abs() < 5e-4 => format!("{:.3}", 0.0),
        Some(x) => format!("{x:.3}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_args_round_trip_values() {
        let p = Params {
            length: 0.47,
            d1: 0.3 + 0.1, // 0.4000000000000001: must survive the round trip
            beta1: -90.0,
            ..Params::default()
        };
        let args = p.cli_args();
        let get = |flag: &str| {
            let i = args.iter().position(|a| a == flag).unwrap();
            args[i + 1].parse::<f64>().unwrap()
        };
        assert_eq!(get("--length"), p.length);
        assert_eq!(get("--d1"), p.d1);
        assert_eq!(get("--beta1"), p.beta1);
    }

    #[test]
    fn cli_args_parse_back() {
        let p = Params {
            element: Element::Short,
            length: 0.1,
            axis: Axis::X,
            plane: GridPlane::Yz,
            n1: 3,
            n2: 5,
            d1: 0.7,
            d2: 0.55,
            beta1: 45.5,
            beta2: -30.0,
        };
        assert_eq!(Params::from_cli_args(&p.cli_args()), Ok(p));
        assert!(Params::from_cli_args(&["--freq", "1G"]).is_err());
        assert!(Params::from_cli_args(&["--n1"]).is_err());
    }

    #[test]
    fn grid_maximum_is_zero_db() {
        let g = PatternGrid::compute(&Params::default().radiator(), GridQuality::Full);
        assert_eq!(g.relative_db.len(), g.n_theta * g.n_phi);
        let m = g.relative_db.iter().copied().fold(f32::MIN, f32::max);
        assert!(m.abs() < 1e-6);
    }

    #[test]
    fn broadside_array_summary() {
        // Four isotropic sources λ/2 apart: D = 4 exactly (closed form).
        let p = Params {
            element: Element::Isotropic,
            ..Params::default()
        };
        let s = ViewSummary::compute(&p.radiator()).unwrap();
        assert!((s.directivity - 4.0).abs() < 1e-9, "{}", s.directivity);
        // The maximum lies on the broadside circle (the yz-plane): one principal plane is
        // that circle (flat), the other contains the array axis (a real beam).
        assert_ne!(s.e.flat, s.h.flat);
        let beam = if s.e.flat { s.h } else { s.e };
        assert!(beam.hpbw_deg.is_some() && beam.sll_db.is_some());
    }

    /// Timing of the largest configurations (run with `--release --ignored --nocapture`).
    #[test]
    #[ignore]
    fn timing_worst_case() {
        for (n, d) in [(16, 2.0), (16, 0.5), (4, 0.5)] {
            let p = Params {
                n1: n,
                n2: n,
                d1: d,
                d2: d,
                ..Params::default()
            };
            let src = p.radiator();
            let t = std::time::Instant::now();
            let g = PatternGrid::compute(&src, GridQuality::Full);
            let tg = t.elapsed();
            let tp = std::time::Instant::now();
            let gp = PatternGrid::compute(&src, GridQuality::Preview);
            let tp = tp.elapsed();
            let m = crate::mesh::pattern_mesh(&g, 30.0, 1.0);
            let tm = t.elapsed() - tg;
            let t = std::time::Instant::now();
            ViewSummary::compute(&src).unwrap();
            println!(
                "{n}×{n}, d = {d} λ: grid {}×{} in {:.0} ms (preview {}×{} in {:.0} ms),                  mesh ({} vertices) {:.0} ms, summary {:.0} ms",
                g.n_theta,
                g.n_phi,
                tg.as_secs_f64() * 1e3,
                gp.n_theta,
                gp.n_phi,
                tp.as_secs_f64() * 1e3,
                m.vertices.len(),
                tm.as_secs_f64() * 1e3,
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}
