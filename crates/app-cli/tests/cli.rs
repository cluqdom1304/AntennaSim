//! End-to-end tests of the `antennasim` binary: run it, read the CSV files back and check
//! them against known values.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_antennasim"))
}

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("antennasim-test-{}-{name}", std::process::id()))
}

fn run(args: &[&str]) -> String {
    let out = bin().args(args).output().expect("failed to run antennasim");
    assert!(
        out.status.success(),
        "antennasim {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn read_csv(path: &PathBuf) -> (Vec<String>, Vec<Vec<String>>) {
    let text = std::fs::read_to_string(path).unwrap();
    let _ = std::fs::remove_file(path);
    let mut lines = text.lines();
    let header = lines
        .next()
        .unwrap()
        .split(',')
        .map(str::to_owned)
        .collect();
    let rows = lines
        .map(|l| l.split(',').map(str::to_owned).collect())
        .collect();
    (header, rows)
}

fn col(header: &[String], name: &str) -> usize {
    header.iter().position(|h| h == name).unwrap()
}

#[test]
fn half_wave_dipole_summary_and_csv() {
    let cuts = temp("cuts.csv");
    let grid = temp("grid.csv");
    let stdout = run(&[
        "dipole",
        "--radius",
        "1e-6",
        "--cuts-csv",
        cuts.to_str().unwrap(),
        "--grid-csv",
        grid.to_str().unwrap(),
        "--grid-step",
        "5",
    ]);
    assert!(stdout.contains("1.6409224 (2.1509 dBi)"), "{stdout}");
    assert!(stdout.contains("73.0790 + j42.5147 Ω"), "{stdout}");
    assert!(stdout.contains("78.078"), "{stdout}");

    let (h, rows) = read_csv(&cuts);
    // Three principal cuts plus the E- and H-planes, 360 samples each at the default 1° step.
    assert_eq!(rows.len(), 5 * 360);
    let (c_cut, c_theta, c_d) = (
        col(&h, "cut"),
        col(&h, "theta_deg"),
        col(&h, "directivity_dbi"),
    );
    let broadside: Vec<f64> = rows
        .iter()
        .filter(|r| r[c_cut] == "elevation φ=0°" && r[c_theta] == "90")
        .map(|r| r[c_d].parse().unwrap())
        .collect();
    assert_eq!(broadside.len(), 2); // θ = 90° at φ = 0° and at φ = 180°
    for d in broadside {
        assert!((d - 2.150880).abs() < 1e-6, "{d}");
    }

    let (h, rows) = read_csv(&grid);
    assert_eq!(rows.len(), 37 * 72);
    let dmax = rows
        .iter()
        .map(|r| r[col(&h, "directivity_dbi")].parse::<f64>().unwrap())
        .fold(f64::NEG_INFINITY, f64::max);
    assert!((dmax - 2.150880).abs() < 1e-6);
}

#[test]
fn monopole_and_array() {
    let stdout = run(&["monopole", "--radius", "1e-6"]);
    assert!(stdout.contains("(5.1612 dBi)"), "{stdout}");
    assert!(stdout.contains("36.5395 + j21.2574 Ω"), "{stdout}");

    let stdout = run(&[
        "array",
        "--element",
        "isotropic",
        "--n1",
        "10",
        "--plane",
        "zx",
    ]);
    assert!(
        stdout.contains("Directivity             : 10 (10.0000 dBi)"),
        "{stdout}"
    );
    assert!(stdout.contains("-12.966"), "{stdout}");
}

#[test]
fn mutual_impedance_sweep_csv() {
    let csv = temp("mutual.csv");
    run(&[
        "mutual",
        "--spacing",
        "0.1:3:0.1",
        "--csv",
        csv.to_str().unwrap(),
    ]);
    let (h, rows) = read_csv(&csv);
    assert_eq!(rows.len(), 30);
    let row = rows
        .iter()
        .find(|r| (r[0].parse::<f64>().unwrap() - 0.5).abs() < 1e-9)
        .unwrap();
    let r21: f64 = row[col(&h, "r21_loop_ohm")].parse().unwrap();
    let x21: f64 = row[col(&h, "x21_loop_ohm")].parse().unwrap();
    assert!((r21 - -12.523407444).abs() < 1e-8 && (x21 - -29.907935914).abs() < 1e-8);
}

#[test]
fn invalid_input_is_reported() {
    let out = bin().args(["dipole", "--length", "half"]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("invalid length"));
}
