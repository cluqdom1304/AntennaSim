//! Console summary and CSV export, shared by all subcommands.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::fmt::Write as _;
use std::path::Path;

use em_core::C64;
use em_post::{
    Cut, DirectivityReport, Radiator, analyze_cut, directivity_report, power_db, sample_cut,
    spherical_components,
};

use crate::Common;
use crate::units::fmt_sig;

/// Floor for dB values written to CSV files (exact nulls).
const DB_FLOOR: f64 = -300.0;

/// Compact CSV number: shortest round-trip representation, in exponent form for very
/// small or very large magnitudes.
fn num(v: f64) -> String {
    let a = v.abs();
    if v == 0.0 {
        "0".into()
    } else if !(1e-4..1e9).contains(&a) {
        format!("{v:e}")
    } else {
        format!("{v}")
    }
}

/// Angle in degrees for CSV output, rounded to 1e-9° to hide round-off.
fn ang(rad: f64) -> String {
    let d = (rad.to_degrees() * 1e9).round() / 1e9;
    num(if d == 0.0 { 0.0 } else { d })
}

pub fn fmt_ohm(z: C64) -> String {
    let sign = if z.im < 0.0 { '−' } else { '+' };
    format!("{:.4} {sign} j{:.4} Ω", z.re, z.im.abs())
}

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// Incremental console report for one model.
pub struct Report<'a> {
    common: &'a Common,
    directivity: Option<DirectivityReport>,
}

impl<'a> Report<'a> {
    pub fn new(model: String, common: &'a Common) -> Self {
        println!("AntennaSim — analytical model (level L0: assumed current distribution)");
        let r = Self {
            common,
            directivity: None,
        };
        r.line("Model", model);
        r.line(
            "Frequency",
            format!(
                "{} (λ = {} m)",
                common.freq,
                fmt_sig(common.freq.wavelength(), 8)
            ),
        );
        r
    }

    pub fn line(&self, label: &str, value: String) {
        println!("  {label:<24}: {value}");
    }

    pub fn warning(&self, msg: &str) {
        println!("  WARNING: {msg}");
    }

    pub fn reference_current(&self, what: &str) {
        self.line("Reference", what.into());
    }

    pub fn radiation<R: Radiator + ?Sized>(&mut self, src: &R) -> Res<DirectivityReport> {
        let rep = directivity_report(src);
        if rep.radiated_power.is_nan() || rep.radiated_power <= 0.0 {
            return Err("the model radiates no power".into());
        }
        self.line(
            "Radiated power",
            format!("{} W", fmt_sig(rep.radiated_power, 8)),
        );
        let dir = rep.maximum.direction;
        self.line(
            "Directivity",
            format!(
                "{} ({:.4} dBi) at θ = {:.3}°, φ = {:.3}°",
                fmt_sig(rep.directivity, 8),
                rep.directivity_dbi(),
                dir.theta_deg(),
                dir.phi_deg()
            ),
        );
        self.directivity = Some(rep);
        Ok(rep)
    }

    /// Principal cuts, plus the two cuts through the beam maximum when none of the
    /// principal ones contains it.
    fn cut_list<R: Radiator + ?Sized>(&self, src: &R) -> Vec<Cut> {
        let mut cuts = vec![
            Cut::Elevation { phi: 0.0 },
            Cut::Elevation { phi: FRAC_PI_2 },
            Cut::Azimuth { theta: FRAC_PI_2 },
        ];
        if let Some(rep) = &self.directivity {
            let best = cuts
                .iter()
                .map(|c| analyze_cut(src, *c).peak.intensity)
                .fold(0.0, f64::max);
            if best < rep.maximum.intensity * (1.0 - 1e-9) {
                let d = rep.maximum.direction;
                cuts.push(Cut::Elevation { phi: d.phi });
                cuts.push(Cut::Azimuth { theta: d.theta });
            }
        }
        cuts
    }

    pub fn cuts<R: Radiator + ?Sized>(&self, src: &R) -> Res {
        let rep = self
            .directivity
            .ok_or("radiation() must run before cuts()")?;
        println!(
            "  {:<22} {:>9} {:>8} {:>5} {:>9} {:>9} {:>9}",
            "Pattern cut", "peak dBi", "at (°)", "beams", "HPBW (°)", "FNBW (°)", "SLL (dB)"
        );
        for cut in self.cut_list(src) {
            let a = analyze_cut(src, cut);
            let deg = |x: Option<f64>| x.map_or("—".into(), |v| format!("{:.3}", v.to_degrees()));
            let sll = a
                .side_lobe_level_db()
                .map_or("—".into(), |v| format!("{v:.3}"));
            let peak = power_db(rep.directivity_for(a.peak.intensity));
            let (at, beams) = if a.flat {
                ("omni".to_string(), "—".to_string())
            } else {
                (
                    format!("{:.3}", a.peak.angle.to_degrees()),
                    a.main_lobes.len().to_string(),
                )
            };
            println!(
                "  {:<22} {:>9.4} {:>8} {:>5} {:>9} {:>9} {:>9}",
                cut.label(),
                peak,
                at,
                beams,
                deg(a.hpbw),
                deg(a.fnbw),
                sll
            );
        }
        Ok(())
    }

    pub fn export<R: Radiator + ?Sized>(&self, src: &R) -> Res {
        let rep = self
            .directivity
            .ok_or("radiation() must run before export()")?;
        if let Some(path) = &self.common.cuts_csv {
            write_cuts(path, src, &rep, &self.cut_list(src), self.common.cut_step)?;
            println!("  Wrote {}", path.display());
        }
        if let Some(path) = &self.common.grid_csv {
            write_grid(path, src, &rep, self.common.grid_step)?;
            println!("  Wrote {}", path.display());
        }
        Ok(())
    }
}

fn steps(step_deg: f64, span_deg: f64) -> Res<usize> {
    if !step_deg.is_finite() || step_deg <= 0.0 || step_deg > span_deg {
        return Err(format!("invalid angular step {step_deg}°").into());
    }
    Ok((span_deg / step_deg).round() as usize)
}

fn write_cuts<R: Radiator + ?Sized>(
    path: &Path,
    src: &R,
    rep: &DirectivityReport,
    cuts: &[Cut],
    step_deg: f64,
) -> Res {
    let n = steps(step_deg, 360.0)?;
    let mut s = String::from(
        "cut,angle_deg,theta_deg,phi_deg,directivity_dbi,e_theta_abs_v,e_theta_phase_deg,\
         e_phi_abs_v,e_phi_phase_deg\n",
    );
    for cut in cuts {
        let label = cut.label();
        for p in sample_cut(src, *cut, n) {
            let d = p.direction;
            let f = if src.domain().contains(d.r_hat()) {
                src.far_field(d.r_hat())
            } else {
                em_core::CVec3::ZERO
            };
            let (ft, fp) = spherical_components(f, d.theta, d.phi);
            let dbi = power_db(rep.directivity_for(p.intensity)).max(DB_FLOOR);
            writeln!(
                s,
                "{label},{},{},{},{},{},{},{},{}",
                ang(p.angle),
                ang(d.theta),
                ang(d.phi),
                num(dbi),
                num(ft.norm()),
                ang(ft.arg()),
                num(fp.norm()),
                ang(fp.arg())
            )?;
        }
    }
    std::fs::write(path, s)?;
    Ok(())
}

fn write_grid<R: Radiator + ?Sized>(
    path: &Path,
    src: &R,
    rep: &DirectivityReport,
    step_deg: f64,
) -> Res {
    let nt = steps(step_deg, 180.0)?;
    let np = steps(step_deg, 360.0)?;
    let mut s = String::from("theta_deg,phi_deg,directivity_dbi,e_theta_abs_v,e_phi_abs_v\n");
    for i in 0..=nt {
        let theta = PI * i as f64 / nt as f64;
        for j in 0..np {
            let phi = TAU * j as f64 / np as f64;
            let r = em_core::Vec3::r_hat(theta, phi);
            let u = em_post::radiation_intensity(src, r);
            let (ft, fp) = if src.domain().contains(r) {
                spherical_components(src.far_field(r), theta, phi)
            } else {
                (C64::ZERO, C64::ZERO)
            };
            writeln!(
                s,
                "{},{},{},{},{}",
                ang(theta),
                ang(phi),
                num(power_db(rep.directivity_for(u)).max(DB_FLOOR)),
                num(ft.norm()),
                num(fp.norm())
            )?;
        }
    }
    std::fs::write(path, s)?;
    Ok(())
}
