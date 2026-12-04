//! Parsing of physical quantities given on the command line.

use std::fmt;
use std::str::FromStr;

use em_core::Vec3;
use em_core::constants::C0;

/// A frequency in hertz. Accepts `300e6`, `300M`, `14.2MHz`, `2.4 GHz`, `500k`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frequency(f64);

impl Frequency {
    pub fn hz(self) -> f64 {
        self.0
    }

    /// Free-space wavelength, m.
    pub fn wavelength(self) -> f64 {
        C0 / self.0
    }
}

impl FromStr for Frequency {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let t = s.trim();
        let t = t
            .strip_suffix("Hz")
            .or_else(|| t.strip_suffix("hz"))
            .unwrap_or(t)
            .trim_end();
        let (num, mult) = match t.chars().last() {
            Some('k') | Some('K') => (&t[..t.len() - 1], 1e3),
            Some('M') => (&t[..t.len() - 1], 1e6),
            Some('G') | Some('g') => (&t[..t.len() - 1], 1e9),
            _ => (t, 1.0),
        };
        let v: f64 = num
            .trim()
            .parse()
            .map_err(|_| format!("invalid frequency '{s}'"))?;
        if !(v > 0.0 && v.is_finite()) {
            return Err(format!("frequency must be positive: '{s}'"));
        }
        Ok(Frequency(v * mult))
    }
}

impl fmt::Display for Frequency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (v, unit) = match self.0 {
            x if x >= 1e9 => (x / 1e9, "GHz"),
            x if x >= 1e6 => (x / 1e6, "MHz"),
            x if x >= 1e3 => (x / 1e3, "kHz"),
            x => (x, "Hz"),
        };
        write!(f, "{} {unit}", trim_float(v))
    }
}

fn trim_float(v: f64) -> String {
    let s = format!("{v:.9}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// A length, either in wavelengths (default) or in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Length {
    Wavelengths(f64),
    Meters(f64),
}

impl Length {
    /// Value in metres for the wavelength `lambda`.
    pub fn meters(self, lambda: f64) -> f64 {
        match self {
            Length::Wavelengths(v) => v * lambda,
            Length::Meters(v) => v,
        }
    }

    /// "0.5 λ (0.49965 m)".
    pub fn describe(meters: f64, lambda: f64) -> String {
        format!(
            "{} λ ({} m)",
            fmt_sig(meters / lambda, 6),
            fmt_sig(meters, 6)
        )
    }
}

/// Formats with `digits` significant digits, without trailing zeros.
pub fn fmt_sig(x: f64, digits: usize) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let mag = x.abs().log10().floor() as i32;
    if !(-4..6).contains(&mag) {
        let s = format!("{:.*e}", digits.saturating_sub(1), x);
        let (mantissa, exp) = s.split_once('e').unwrap_or((&s, "0"));
        let mantissa = if mantissa.contains('.') {
            mantissa.trim_end_matches('0').trim_end_matches('.')
        } else {
            mantissa
        };
        return format!("{mantissa}e{exp}");
    }
    let decimals = (digits as i32 - 1 - mag).max(0) as usize;
    let s = format!("{x:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

impl FromStr for Length {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let t = s.trim();
        let units: [(&str, Option<f64>); 7] = [
            ("lambda", None),
            ("λ", None),
            ("wl", None),
            ("mm", Some(1e-3)),
            ("cm", Some(1e-2)),
            ("m", Some(1.0)),
            ("", None),
        ];
        for (suffix, scale) in units {
            if let Some(num) = t.strip_suffix(suffix) {
                let v: f64 = match num.trim().parse() {
                    Ok(v) => v,
                    Err(_) if suffix.is_empty() => return Err(format!("invalid length '{s}'")),
                    Err(_) => continue,
                };
                if !v.is_finite() {
                    return Err(format!("invalid length '{s}'"));
                }
                return Ok(match scale {
                    Some(k) => Length::Meters(v * k),
                    None => Length::Wavelengths(v),
                });
            }
        }
        Err(format!("invalid length '{s}'"))
    }
}

/// Parses `x`, `y`, `z` (optionally signed, e.g. `-x`) or a vector `a,b,c`.
pub fn parse_axis(s: &str) -> Result<Vec3, String> {
    let t = s.trim().to_ascii_lowercase();
    let (sign, name) = match t.strip_prefix('-') {
        Some(rest) => (-1.0, rest),
        None => (1.0, t.trim_start_matches('+')),
    };
    let v = match name {
        "x" => Vec3::X,
        "y" => Vec3::Y,
        "z" => Vec3::Z,
        _ => {
            let c: Vec<f64> = t
                .split(',')
                .map(|x| x.trim().parse::<f64>())
                .collect::<Result<_, _>>()
                .map_err(|_| format!("invalid axis '{s}': use x, y, z or a,b,c"))?;
            if c.len() != 3 {
                return Err(format!("invalid axis '{s}': use x, y, z or a,b,c"));
            }
            return normalize(Vec3::new(c[0], c[1], c[2]), s);
        }
    };
    Ok(v * sign)
}

fn normalize(v: Vec3, s: &str) -> Result<Vec3, String> {
    let n = v.norm();
    if n > 0.0 && n.is_finite() {
        Ok(v * (1.0 / n))
    } else {
        Err(format!("invalid axis '{s}': zero vector"))
    }
}

/// Parses a single length or a range `start:stop:step` (inclusive of `stop`).
pub fn parse_range(s: &str) -> Result<Vec<Length>, String> {
    let parts: Vec<&str> = s.split(':').collect();
    match parts.as_slice() {
        [one] => Ok(vec![one.parse()?]),
        [a, b, c] => {
            let (a, b, c): (Length, Length, Length) = (a.parse()?, b.parse()?, c.parse()?);
            let (start, stop, step, wl) = match (a, b, c) {
                (Length::Wavelengths(a), Length::Wavelengths(b), Length::Wavelengths(c)) => {
                    (a, b, c, true)
                }
                (Length::Meters(a), Length::Meters(b), Length::Meters(c)) => (a, b, c, false),
                _ => {
                    return Err(format!(
                        "range '{s}': use the same unit for all three parts"
                    ));
                }
            };
            if !step.is_finite() || step <= 0.0 || stop < start {
                return Err(format!("range '{s}': need start ≤ stop and step > 0"));
            }
            let n = ((stop - start) / step + 1e-9).floor() as usize;
            if n > 1_000_000 {
                return Err(format!("range '{s}' has too many points"));
            }
            Ok((0..=n)
                .map(|i| {
                    let v = start + i as f64 * step;
                    if wl {
                        Length::Wavelengths(v)
                    } else {
                        Length::Meters(v)
                    }
                })
                .collect())
        }
        _ => Err(format!(
            "invalid range '{s}': use a value or start:stop:step"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequencies() {
        assert_eq!("300M".parse::<Frequency>().unwrap().hz(), 300e6);
        assert_eq!("14.2MHz".parse::<Frequency>().unwrap().hz(), 14.2e6);
        assert_eq!("2.4 GHz".parse::<Frequency>().unwrap().hz(), 2.4e9);
        assert_eq!("500k".parse::<Frequency>().unwrap().hz(), 5e5);
        assert_eq!("1e6".parse::<Frequency>().unwrap().hz(), 1e6);
        assert!("-3M".parse::<Frequency>().is_err());
        assert!("abc".parse::<Frequency>().is_err());
        assert_eq!(
            "299.792458MHz".parse::<Frequency>().unwrap().wavelength(),
            1.0
        );
        assert_eq!(Frequency(14.2e6).to_string(), "14.2 MHz");
    }

    #[test]
    fn lengths() {
        assert_eq!("0.5".parse::<Length>().unwrap(), Length::Wavelengths(0.5));
        assert_eq!("0.5λ".parse::<Length>().unwrap(), Length::Wavelengths(0.5));
        assert_eq!(
            "0.25lambda".parse::<Length>().unwrap(),
            Length::Wavelengths(0.25)
        );
        assert_eq!("1.2m".parse::<Length>().unwrap(), Length::Meters(1.2));
        assert_eq!("30cm".parse::<Length>().unwrap(), Length::Meters(0.3));
        assert_eq!("5mm".parse::<Length>().unwrap(), Length::Meters(0.005));
        assert!("5 parsecs".parse::<Length>().is_err());
        assert_eq!(Length::describe(0.5, 1.0), "0.5 λ (0.5 m)");
        assert_eq!(fmt_sig(1e-6, 6), "1e-6");
        assert_eq!(fmt_sig(1.25e-7, 6), "1.25e-7");
    }

    #[test]
    fn axes_and_ranges() {
        assert_eq!(parse_axis("x").unwrap(), Vec3::X);
        assert_eq!(parse_axis("-z").unwrap(), Vec3::Z * -1.0);
        let v = parse_axis("1,0,1").unwrap();
        assert!((v.norm() - 1.0).abs() < 1e-15 && (v.x - v.z).abs() < 1e-15);
        assert!(parse_axis("0,0,0").is_err());
        let r = parse_range("0.1:0.5:0.1").unwrap();
        assert_eq!(r.len(), 5);
        assert_eq!(parse_range("0.3").unwrap(), vec![Length::Wavelengths(0.3)]);
        assert!(parse_range("1:0:0.1").is_err());
        assert!(parse_range("0.1:1m:0.1").is_err());
    }
}
