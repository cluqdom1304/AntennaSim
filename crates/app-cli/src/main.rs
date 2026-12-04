//! `antennasim`: command-line front end for AntennaSim.
//!
//! Every subcommand builds a model, prints a summary (radiated power, directivity, beam
//! parameters, impedances) and can export pattern cuts and the full 3D pattern as CSV.
//! Lengths are in wavelengths unless they carry a unit (`m`, `cm`, `mm`).

mod output;
mod units;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use em_analytic::induced_emf::{self, Filament};
use em_analytic::{CircularLoop, CurrentDistribution, Isotropic, LinearDipole, Monopole};
use em_arrays::{ArrayFactor, PhasedArray, excitation, layout};
use em_core::{C64, Vec3};
use em_post::Radiator;

use crate::output::{Report, fmt_ohm};
use crate::units::{Frequency, Length, parse_axis, parse_range};

#[derive(Parser, Debug)]
#[command(
    name = "antennasim",
    version,
    about = "AntennaSim: electromagnetic antenna simulator (analytical models, level L0)",
    after_help = "Lengths are in wavelengths unless they carry a unit: 0.5, 0.5λ, 1.2m, 30cm, 5mm.\n\
                  Frequencies accept k, M and G prefixes: 145M, 14.2MHz, 2.4G."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Straight dipole: Hertzian (uniform), short (triangular) or sinusoidal current.
    Dipole(DipoleArgs),
    /// Vertical sinusoidal monopole over an infinite perfect ground plane.
    Monopole(MonopoleArgs),
    /// Circular loop with uniform current.
    Loop(LoopArgs),
    /// Array of identical elements on a line or a rectangular grid.
    Array(ArrayArgs),
    /// Mutual impedance between two parallel sinusoidal dipoles (single value or sweep).
    Mutual(MutualArgs),
}

#[derive(Args, Debug)]
struct Common {
    /// Frequency (Hz, with optional k/M/G prefix). The default makes λ = 1 m.
    #[arg(long, short, default_value = "299.792458MHz")]
    freq: Frequency,
    /// Write the principal pattern cuts to this CSV file.
    #[arg(long)]
    cuts_csv: Option<PathBuf>,
    /// Angular step of the exported cuts, degrees.
    #[arg(long, default_value_t = 1.0)]
    cut_step: f64,
    /// Write the full 3D pattern (θ, φ grid) to this CSV file.
    #[arg(long)]
    grid_csv: Option<PathBuf>,
    /// Angular step of the exported 3D grid, degrees.
    #[arg(long, default_value_t = 2.0)]
    grid_step: f64,
}

#[derive(ValueEnum, Clone, Copy, Debug)]
enum Current {
    /// Uniform current (ideal Hertzian dipole).
    Uniform,
    /// Triangular current (short dipole).
    Triangular,
    /// Sinusoidal current (thin dipole of any length).
    Sinusoidal,
}

impl From<Current> for CurrentDistribution {
    fn from(c: Current) -> Self {
        match c {
            Current::Uniform => CurrentDistribution::Uniform,
            Current::Triangular => CurrentDistribution::Triangular,
            Current::Sinusoidal => CurrentDistribution::Sinusoidal,
        }
    }
}

#[derive(Args, Debug)]
struct DipoleArgs {
    /// Total length.
    #[arg(long, short, default_value = "0.5")]
    length: Length,
    /// Current distribution.
    #[arg(long, value_enum, default_value_t = Current::Sinusoidal)]
    current: Current,
    /// Orientation: x, y, z or a vector such as 1,0,1.
    #[arg(long, default_value = "z", value_parser = parse_axis)]
    axis: Vec3,
    /// Wire radius, for the input impedance (sinusoidal current only).
    #[arg(long, default_value = "0.001")]
    radius: Length,
    #[command(flatten)]
    common: Common,
}

#[derive(Args, Debug)]
struct MonopoleArgs {
    /// Height above the ground plane.
    #[arg(long, default_value = "0.25")]
    height: Length,
    /// Wire radius, for the input impedance.
    #[arg(long, default_value = "0.001")]
    radius: Length,
    #[command(flatten)]
    common: Common,
}

#[derive(Args, Debug)]
struct LoopArgs {
    /// Circumference C = 2πa.
    #[arg(long, default_value = "0.1")]
    circumference: Length,
    /// Normal to the loop plane: x, y, z or a vector.
    #[arg(long, default_value = "z", value_parser = parse_axis)]
    axis: Vec3,
    #[command(flatten)]
    common: Common,
}

#[derive(ValueEnum, Clone, Copy, Debug)]
enum ElementKind {
    /// Isotropic point source (array factor only).
    Isotropic,
    /// Ideal Hertzian dipole.
    Hertzian,
    /// Short dipole (triangular current).
    Short,
    /// Sinusoidal-current dipole.
    Dipole,
}

#[derive(Args, Debug)]
struct ArrayArgs {
    /// Element type.
    #[arg(long, value_enum, default_value_t = ElementKind::Dipole)]
    element: ElementKind,
    /// Element length (dipole elements).
    #[arg(long, default_value = "0.5")]
    length: Length,
    /// Element orientation: x, y, z or a vector.
    #[arg(long, default_value = "z", value_parser = parse_axis)]
    axis: Vec3,
    /// Grid plane: two axis letters; the first one is the direction of --n1.
    /// `xy` places a line along x (with --n2 1) or a grid in the XY plane.
    #[arg(long, default_value = "xy")]
    plane: String,
    /// Number of elements along the first axis.
    #[arg(long, default_value_t = 4)]
    n1: usize,
    /// Number of elements along the second axis.
    #[arg(long, default_value_t = 1)]
    n2: usize,
    /// Spacing along the first axis.
    #[arg(long, default_value = "0.5")]
    d1: Length,
    /// Spacing along the second axis.
    #[arg(long, default_value = "0.5")]
    d2: Length,
    /// Progressive phase along the first axis, degrees.
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    beta1: f64,
    /// Progressive phase along the second axis, degrees.
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    beta2: f64,
    /// Steer the beam to θ,φ in degrees (overrides --beta1/--beta2), e.g. 30,0.
    #[arg(long)]
    steer: Option<String>,
    #[command(flatten)]
    common: Common,
}

#[derive(Args, Debug)]
struct MutualArgs {
    /// Length of dipole 1.
    #[arg(long, default_value = "0.5")]
    length1: Length,
    /// Length of dipole 2.
    #[arg(long, default_value = "0.5")]
    length2: Length,
    /// Side-by-side distance between the axes; a value or a range start:stop:step.
    #[arg(long, default_value = "0.5")]
    spacing: String,
    /// Offset of dipole 2 along the common axis direction (0 = side by side).
    #[arg(long, default_value = "0")]
    stagger: Length,
    /// Wire radius, for the self impedances.
    #[arg(long, default_value = "0.001")]
    radius: Length,
    /// Frequency (Hz, with optional k/M/G prefix).
    #[arg(long, short, default_value = "299.792458MHz")]
    freq: Frequency,
    /// Write the sweep to this CSV file.
    #[arg(long)]
    csv: Option<PathBuf>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Dipole(a) => run_dipole(a),
        Command::Monopole(a) => run_monopole(a),
        Command::Loop(a) => run_loop(a),
        Command::Array(a) => run_array(a),
        Command::Mutual(a) => run_mutual(a),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

type Res = Result<(), Box<dyn std::error::Error>>;

fn axis_label(v: Vec3) -> String {
    for (name, a) in [("x", Vec3::X), ("y", Vec3::Y), ("z", Vec3::Z)] {
        if (v - a).norm() < 1e-12 {
            return name.into();
        }
    }
    format!("({:.3}, {:.3}, {:.3})", v.x, v.y, v.z)
}

fn run_dipole(a: DipoleArgs) -> Res {
    let f = a.common.freq.hz();
    let lambda = a.common.freq.wavelength();
    let length = a.length.meters(lambda);
    let dip = LinearDipole::new(f, length, a.current.into()).with_axis(a.axis);
    let kind = match a.current {
        Current::Uniform => "Hertzian dipole (uniform current)",
        Current::Triangular => "short dipole (triangular current)",
        Current::Sinusoidal => "dipole (sinusoidal current)",
    };
    let mut r = Report::new(
        format!(
            "{kind}, L = {}, axis {}",
            Length::describe(length, lambda),
            axis_label(dip.axis)
        ),
        &a.common,
    );
    let ref_name = match a.current {
        Current::Sinusoidal => "maximum current I_m = 1 A",
        _ => "feed current 1 A",
    };
    r.reference_current(ref_name);
    let summary = r.radiation(&dip)?;
    r.line(
        "Radiation resistance",
        format!(
            "{:.6} Ω (from P_rad; closed form {:.6} Ω)",
            2.0 * summary.radiated_power,
            dip.radiation_resistance()
        ),
    );
    if let Current::Sinusoidal = a.current {
        let radius = a.radius.meters(lambda);
        let k = dip.kh() / dip.half_length();
        let z_loop = induced_emf::self_impedance(k, &dip.filament(), radius);
        r.line(
            "Impedance (induced EMF)",
            format!(
                "{} referred to I_m; wire radius {}",
                fmt_ohm(z_loop),
                Length::describe(radius, lambda)
            ),
        );
        let kh = dip.kh();
        match induced_emf::loop_to_input(z_loop, kh, kh) {
            Some(z) => r.line("Input impedance", fmt_ohm(z)),
            None => r.line(
                "Input impedance",
                "undefined: the sinusoidal current vanishes at the feed (L = nλ)".into(),
            ),
        }
    }
    r.cuts(&dip)?;
    r.export(&dip)
}

fn run_monopole(a: MonopoleArgs) -> Res {
    let lambda = a.common.freq.wavelength();
    let h = a.height.meters(lambda);
    let mono = Monopole::new(a.common.freq.hz(), h);
    let mut r = Report::new(
        format!(
            "vertical monopole over infinite PEC ground, h = {}",
            Length::describe(h, lambda)
        ),
        &a.common,
    );
    r.reference_current("maximum current I_m = 1 A");
    let summary = r.radiation(&mono)?;
    r.line(
        "Radiation resistance",
        format!(
            "{:.6} Ω (from P_rad; closed form {:.6} Ω)",
            2.0 * summary.radiated_power,
            mono.radiation_resistance()
        ),
    );
    let radius = a.radius.meters(lambda);
    match mono.input_impedance(radius) {
        Some(z) => r.line(
            "Input impedance",
            format!(
                "{} (induced EMF, wire radius {})",
                fmt_ohm(z),
                Length::describe(radius, lambda)
            ),
        ),
        None => r.line(
            "Input impedance",
            "undefined: the base current vanishes (h = nλ/2)".into(),
        ),
    }
    r.cuts(&mono)?;
    r.export(&mono)
}

fn run_loop(a: LoopArgs) -> Res {
    let lambda = a.common.freq.wavelength();
    let c = a.circumference.meters(lambda);
    let lp = CircularLoop::new(a.common.freq.hz(), c / std::f64::consts::TAU).with_axis(a.axis);
    let mut r = Report::new(
        format!(
            "circular loop (uniform current), C = {}, normal {}",
            Length::describe(c, lambda),
            axis_label(lp.axis)
        ),
        &a.common,
    );
    if c > 0.1 * lambda {
        r.warning("uniform current is a poor assumption for C > λ/10");
    }
    r.reference_current("loop current 1 A");
    let summary = r.radiation(&lp)?;
    r.line(
        "Radiation resistance",
        format!(
            "{:.6e} Ω (from P_rad; small-loop formula {:.6e} Ω)",
            2.0 * summary.radiated_power,
            lp.small_loop_radiation_resistance()
        ),
    );
    r.cuts(&lp)?;
    r.export(&lp)
}

fn plane_axes(plane: &str) -> Result<(Vec3, Vec3), String> {
    let axis = |c: char| match c {
        'x' | 'X' => Ok(Vec3::X),
        'y' | 'Y' => Ok(Vec3::Y),
        'z' | 'Z' => Ok(Vec3::Z),
        _ => Err(format!("invalid axis letter '{c}' in --plane")),
    };
    let chars: Vec<char> = plane.chars().collect();
    if chars.len() != 2 || chars[0].eq_ignore_ascii_case(&chars[1]) {
        return Err("--plane needs two different axis letters, e.g. xy or zx".into());
    }
    Ok((axis(chars[0])?, axis(chars[1])?))
}

fn run_array(a: ArrayArgs) -> Res {
    if a.n1 == 0 || a.n2 == 0 {
        return Err("--n1 and --n2 must be at least 1".into());
    }
    let f = a.common.freq.hz();
    let lambda = a.common.freq.wavelength();
    let k = std::f64::consts::TAU / lambda;
    let (ax1, ax2) = plane_axes(&a.plane)?;
    let (d1, d2) = (a.d1.meters(lambda), a.d2.meters(lambda));
    let positions = layout::rectangular(a.n1, a.n2, d1, d2, ax1, ax2);
    let (weights, law) = match &a.steer {
        Some(s) => {
            let v: Vec<f64> = s
                .split(',')
                .map(|x| x.trim().parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid --steer '{s}', expected θ,φ in degrees"))?;
            if v.len() != 2 {
                return Err(format!("invalid --steer '{s}', expected θ,φ in degrees").into());
            }
            let dir = Vec3::r_hat(v[0].to_radians(), v[1].to_radians());
            (
                excitation::steering(k, &positions, dir),
                format!("phases steered to θ = {}°, φ = {}°", v[0], v[1]),
            )
        }
        None => (
            excitation::progressive(a.n1, a.n2, a.beta1.to_radians(), a.beta2.to_radians()),
            if a.n2 == 1 {
                format!("uniform amplitude, progressive phase β = {}°", a.beta1)
            } else {
                format!(
                    "uniform amplitude, progressive phase β1 = {}°, β2 = {}°",
                    a.beta1, a.beta2
                )
            },
        ),
    };
    let af = ArrayFactor::new(f, positions, weights);
    let geometry = if a.n2 == 1 {
        format!(
            "{} elements along {}, spacing {}; {law}",
            a.n1,
            axis_label(ax1),
            Length::describe(d1, lambda),
        )
    } else {
        format!(
            "{} × {} elements, d1 = {} along {}, d2 = {} along {}; {law}",
            a.n1,
            a.n2,
            Length::describe(d1, lambda),
            axis_label(ax1),
            Length::describe(d2, lambda),
            axis_label(ax2),
        )
    };
    let length = a.length.meters(lambda);
    let (element, title): (Box<dyn Radiator>, String) = match a.element {
        ElementKind::Isotropic => (Box::new(Isotropic::new(f)), "isotropic sources".into()),
        ElementKind::Hertzian | ElementKind::Short | ElementKind::Dipole => {
            let dist = match a.element {
                ElementKind::Hertzian => CurrentDistribution::Uniform,
                ElementKind::Short => CurrentDistribution::Triangular,
                _ => CurrentDistribution::Sinusoidal,
            };
            let d = LinearDipole::new(f, length, dist).with_axis(a.axis);
            let kind = match dist {
                CurrentDistribution::Uniform => "Hertzian dipoles",
                CurrentDistribution::Triangular => "short dipoles",
                CurrentDistribution::Sinusoidal => "sinusoidal-current dipoles",
            };
            let t = format!(
                "{kind}, L = {}, axis {}",
                Length::describe(length, lambda),
                axis_label(d.axis)
            );
            (Box::new(d), t)
        }
    };
    let arr = PhasedArray::new(element, af);
    let mut r = Report::new(format!("array of {title}"), &a.common);
    r.line("Geometry", geometry);
    r.reference_current("element reference current × excitation weight");
    r.radiation(&arr)?;
    r.cuts(&arr)?;
    r.export(&arr)
}

fn run_mutual(a: MutualArgs) -> Res {
    let lambda = a.freq.wavelength();
    let k = std::f64::consts::TAU / lambda;
    let (l1, l2) = (a.length1.meters(lambda), a.length2.meters(lambda));
    let stagger = a.stagger.meters(lambda);
    let radius = a.radius.meters(lambda);
    let spacings: Vec<f64> = parse_range(&a.spacing)?
        .into_iter()
        .map(|s| s.meters(lambda))
        .collect();
    let f1 = Filament {
        center: Vec3::ZERO,
        axis: Vec3::Z,
        half_length: 0.5 * l1,
    };
    let (kh1, kh2) = (k * 0.5 * l1, k * 0.5 * l2);

    println!("AntennaSim — mutual impedance, induced EMF method (L0, sinusoidal currents)");
    println!(
        "  Dipoles: L1 = {}, L2 = {}, parallel to z, stagger {}",
        Length::describe(l1, lambda),
        Length::describe(l2, lambda),
        Length::describe(stagger, lambda)
    );
    println!("  Frequency: {} (λ = {:.6} m)", a.freq, lambda);
    let z11 = induced_emf::self_impedance(k, &f1, radius);
    println!(
        "  Z11 = {} (loop-referred, wire radius {})",
        fmt_ohm(z11),
        Length::describe(radius, lambda)
    );

    let mut rows = Vec::new();
    for d in spacings {
        if d.abs() < 1e-12 * lambda && stagger.abs() < 0.5 * (l1 + l2) {
            return Err("the dipoles overlap: use a non-zero spacing or a larger stagger".into());
        }
        let f2 = Filament {
            center: Vec3::new(d, 0.0, stagger),
            axis: Vec3::Z,
            half_length: 0.5 * l2,
        };
        let z = induced_emf::mutual_impedance(k, &f1, &f2);
        rows.push((d, z, induced_emf::loop_to_input(z, kh1, kh2)));
    }
    if rows.len() == 1 {
        let (d, z, zin) = rows[0];
        println!("  Spacing: {}", Length::describe(d, lambda));
        println!("  Z21 = {} (referred to loop currents)", fmt_ohm(z));
        match zin {
            Some(z) => println!("  Z21 = {} (referred to feed currents)", fmt_ohm(z)),
            None => println!("  Z21 referred to feed currents: undefined (L = nλ)"),
        }
    } else {
        println!("  {:>10} {:>14} {:>14}", "d/λ", "R21 (Ω)", "X21 (Ω)");
        for (d, z, _) in &rows {
            println!("  {:>10.4} {:>14.6} {:>14.6}", d / lambda, z.re, z.im);
        }
    }
    if let Some(path) = &a.csv {
        let mut s = String::from(
            "spacing_lambda,stagger_lambda,r21_loop_ohm,x21_loop_ohm,r21_input_ohm,x21_input_ohm\n",
        );
        for (d, z, zin) in &rows {
            let zi = zin.unwrap_or(C64::new(f64::NAN, f64::NAN));
            s.push_str(&format!(
                "{},{},{},{},{},{}\n",
                d / lambda,
                stagger / lambda,
                z.re,
                z.im,
                zi.re,
                zi.im
            ));
        }
        std::fs::write(path, s)?;
        println!("  Wrote {}", path.display());
    }
    Ok(())
}
