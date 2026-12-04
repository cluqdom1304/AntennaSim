//! Phase 2 acceptance: the values shown by the viewer match those of the CLI.
//!
//! For several slider configurations, the viewer model (`app_gui::model`) computes the
//! panel values and writes the equivalent command line; this test runs the `antennasim`
//! binary with that command, parses its output and checks that every value the panel shows
//! (directivity, direction of the maximum, HPBW, FNBW and SLL in the E- and H-planes) is
//! printed identically by the CLI.

use std::process::Command;

use app_gui::model::{Axis, Element, GridPlane, Params, PlaneStats, ViewSummary, fmt3};

fn configurations() -> Vec<(&'static str, Params)> {
    let d = Params::default();
    vec![
        ("viewer defaults: 4 vertical λ/2 dipoles", d),
        (
            "8 × 4 planar array, progressive phases",
            Params {
                n1: 8,
                n2: 4,
                beta1: -60.0,
                beta2: 45.0,
                ..d
            },
        ),
        (
            "10 isotropic sources along z",
            Params {
                element: Element::Isotropic,
                plane: GridPlane::Zx,
                n1: 10,
                ..d
            },
        ),
        (
            "endfire Hertzian dipoles, d = λ/4",
            Params {
                element: Element::Hertzian,
                length: 0.05,
                n1: 6,
                d1: 0.25,
                beta1: -90.0,
                ..d
            },
        ),
        (
            "3 × 3 short dipoles along x in the yz-plane",
            Params {
                element: Element::Short,
                length: 0.1,
                axis: Axis::X,
                plane: GridPlane::Yz,
                n1: 3,
                n2: 3,
                d1: 0.7,
                d2: 0.55,
                beta1: 45.0,
                beta2: -30.0,
            },
        ),
        (
            "5 long dipoles (1.25 λ), grating lobes",
            Params {
                length: 1.25,
                axis: Axis::Y,
                n1: 5,
                d1: 1.3,
                ..d
            },
        ),
    ]
}

/// The values of the panel, formatted as the CLI prints them.
struct Panel {
    dbi: String,
    theta: String,
    phi: String,
    e: [String; 3],
    h: [String; 3],
}

fn panel(s: &ViewSummary) -> Panel {
    let plane = |p: PlaneStats| [fmt3(p.hpbw_deg), fmt3(p.fnbw_deg), fmt3(p.sll_db)];
    Panel {
        dbi: format!("{:.4}", s.directivity_dbi),
        theta: format!("{:.3}", s.theta_deg),
        phi: format!("{:.3}", s.phi_deg),
        e: plane(s.e),
        h: plane(s.h),
    }
}

/// HPBW, FNBW and SLL columns of a row of the CLI's cut table.
fn table_row(stdout: &str, name: &str) -> [String; 3] {
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with(name))
        .unwrap_or_else(|| panic!("no '{name}' row in:\n{stdout}"));
    let cols: Vec<&str> = line.split_whitespace().collect();
    let n = cols.len();
    [cols[n - 3].into(), cols[n - 2].into(), cols[n - 1].into()]
}

#[test]
fn viewer_values_match_the_cli() {
    for (what, params) in configurations() {
        let summary = ViewSummary::compute(&params.radiator()).expect("radiates");
        let gui = panel(&summary);

        let args = params.cli_args();
        let out = Command::new(env!("CARGO_BIN_EXE_antennasim"))
            .args(&args)
            .output()
            .expect("failed to run antennasim");
        assert!(out.status.success(), "{what}: antennasim {args:?} failed");
        let stdout = String::from_utf8(out.stdout).unwrap();

        // "Directivity : 28.345337 (14.5248 dBi) at θ = 37.166°, φ = 51.401°"
        let line = stdout
            .lines()
            .find(|l| l.trim_start().starts_with("Directivity"))
            .unwrap();
        let linear: f64 = line
            .split(':')
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (linear - summary.directivity).abs() <= 1e-7 * summary.directivity,
            "{what}: D {linear} vs {}",
            summary.directivity
        );
        let expected = format!("({} dBi) at θ = {}°, φ = {}°", gui.dbi, gui.theta, gui.phi);
        assert!(
            line.contains(&expected),
            "{what}: CLI '{line}' vs viewer '{expected}'"
        );
        assert_eq!(table_row(&stdout, "E-plane"), gui.e, "{what}: E-plane");
        assert_eq!(table_row(&stdout, "H-plane"), gui.h, "{what}: H-plane");

        println!(
            "{what}\n  {}\n  D = {} dBi at θ = {}°, φ = {}° | E: HPBW {} FNBW {} SLL {} | \
             H: HPBW {} FNBW {} SLL {}  ✔",
            params.cli_command(),
            gui.dbi,
            gui.theta,
            gui.phi,
            gui.e[0],
            gui.e[1],
            gui.e[2],
            gui.h[0],
            gui.h[1],
            gui.h[2]
        );
    }
}
