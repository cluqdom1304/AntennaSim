//! # em-post
//!
//! Post-processing shared by every engine:
//!
//! - [`Radiator`]: the common far-field interface. Analytical models, arrays and (later) the
//!   MoM solvers implement it, and everything downstream (parameters, CLI, viewer) only talks
//!   to this trait.
//! - [`sphere`]: integration over the sphere (radiated power) and the search for the pattern
//!   maximum (directivity).
//! - [`cut`]: analysis of pattern cuts: half-power and first-null beamwidths, main and side
//!   lobes.
//! - [`summary`]: the standard set of analysed cuts (principal cuts, E- and H-planes) that
//!   every front end reports, so that they all show the same numbers.
//!
//! Far-field convention: a radiator returns the complex vector **F**(r̂) such that the
//! radiated field is **E**(r) = **F**(r̂) e^{−jkr}/r (volts, peak amplitude, `e^{+jωt}`).
//! The radiation intensity is U = |**F**|²/(2η₀) in W/sr.

pub mod cut;
mod optimize;
pub mod radiator;
pub mod sphere;
pub mod summary;

pub use cut::{Cut, CutAnalysis, CutSample, Lobe, analyze_cut, sample_cut};
pub use radiator::{Domain, Radiator, radiation_intensity, spherical_components};
pub use sphere::{
    Direction, DirectivityReport, PatternMaximum, SphereQuadrature, directivity_report,
    find_maximum, radiated_power,
};
pub use summary::{CutRole, NamedCut, PatternSummary, principal_planes};

/// Converts a power ratio to decibels, with a floor so that exact nulls stay finite.
pub fn power_db(ratio: f64) -> f64 {
    10.0 * ratio.max(1e-30).log10()
}
